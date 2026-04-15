#!/usr/bin/env python3
"""
index_builder.py
PDF -> markdown text -> chunks -> embeddings -> BM25 + FAISS + metadata

Entry point (called by main.py):
    build_index(markdown_file, cfg, keep_tables=True, do_visualize=False)
"""

import os
import pickle
import pathlib
import re
import json
import queue
import threading
import time
from typing import List, Dict, Tuple, Optional

import faiss
from rank_bm25 import BM25Okapi
from src.embedder import SentenceTransformer

from src.preprocessing.chunking import DocumentChunker, ChunkConfig
from src.preprocessing.extraction import extract_sections_from_markdown

# ----- runtime parallelism knobs (avoid oversubscription) -----
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

# Default keywords to exclude sections
DEFAULT_EXCLUSION_KEYWORDS = ['questions', 'exercises', 'summary', 'references']

# Producer-consumer pipeline configuration
EMBEDDING_BATCH_SIZE = 8  # Chunks per embedding batch
MAX_QUEUE_SIZE = 100  # Maximum chunks in queue before producer waits

# ------------------------ Producer-Consumer Pipeline ------------------------

class ChunkTask:
    """Represents a chunking task with metadata."""
    def __init__(self, chunk_id: int, text: str, metadata: Dict):
        self.chunk_id = chunk_id
        self.text = text
        self.metadata = metadata

class EmbeddingResult:
    """Represents an embedding result."""
    def __init__(self, chunk_id: int, embedding: List[float]):
        self.chunk_id = chunk_id
        self.embedding = embedding

def chunking_producer(
    sections: List[Dict],
    chunker: DocumentChunker,
    chunk_config: ChunkConfig,
    task_queue: queue.Queue,
    use_headings: bool,
    markdown_file: str
) -> Tuple[List[str], List[str], List[Dict]]:
    """
    Producer thread: chunks sections and puts tasks in queue.
    Returns collected chunks/metadata for BM25 (processed in order).
    """
    all_chunks: List[str] = []
    sources: List[str] = []
    metadata: List[Dict] = []
    
    page_to_chunk_ids = {}
    current_page = 1
    total_chunks = 0
    heading_stack = []
    
    page_pattern = re.compile(r'--- Page (\d+) ---')
    
    for i, c in enumerate(sections):
        current_level = c.get('level', 1)
        
        chapter_num = c.get('chapter', 0)
        
        while heading_stack and heading_stack[-1][0] >= current_level:
            heading_stack.pop()
        
        if c['heading'] != "Introduction":
            heading_stack.append((current_level, c['heading']))
        
        path_list = [h[1] for h in heading_stack]
        full_section_path = " ".join(path_list)
        full_section_path = f"Chapter {chapter_num} " + full_section_path
        
        sub_chunks = chunker.chunk(c['content'])
        
        for sub_chunk_id, sub_chunk in enumerate(sub_chunks):
            chunk_pages = set()
            
            fragments = page_pattern.split(sub_chunk)
            
            if fragments[0].strip():
                page_to_chunk_ids.setdefault(current_page, set()).add(total_chunks+sub_chunk_id)
                chunk_pages.add(current_page)
            
            for j in range(1, len(fragments), 2):
                try:
                    new_page = int(fragments[j]) + 1
                    if fragments[j+1].strip():
                        page_to_chunk_ids.setdefault(new_page, set()).add(total_chunks + sub_chunk_id)
                        chunk_pages.add(new_page)
                    current_page = new_page
                except (IndexError, ValueError):
                    continue
            
            clean_chunk = re.sub(page_pattern, '', sub_chunk).strip()
            
            if c["heading"] == "Introduction":
                continue
            
            meta = {
                "filename": markdown_file,
                "mode": chunk_config.to_string(),
                "char_len": len(clean_chunk),
                "word_len": len(clean_chunk.split()),
                "section": c['heading'],
                "section_path": full_section_path,
                "text_preview": clean_chunk[:100],
                "page_numbers": sorted(list(chunk_pages)),
                "chunk_id": total_chunks + sub_chunk_id
            }
            
            if use_headings:
                chunk_prefix = f"Description: {full_section_path} Content: "
            else:
                chunk_prefix = ""
            
            final_chunk = chunk_prefix + clean_chunk
            
            all_chunks.append(final_chunk)
            sources.append(markdown_file)
            metadata.append(meta)
            
            task = ChunkTask(total_chunks + sub_chunk_id, final_chunk, meta)
            task_queue.put(task, block=True)  # Block if queue is full
        
        total_chunks += len(sub_chunks)
    
    task_queue.put(None, block=True)
    
    final_map = {}
    for page, id_set in page_to_chunk_ids.items():
        final_map[page] = sorted(list(id_set))
    
    return all_chunks, sources, metadata, final_map

def embedding_consumer(
    task_queue: queue.Queue,
    result_queue: queue.Queue,
    embedder: SentenceTransformer,
    worker_id: int
):
    """Consumer thread: takes chunks from queue and generates embeddings."""
    while True:
        task = task_queue.get()
        if task is None:  # End signal
            task_queue.put(None)  # Put it back for other consumers
            break
        
        try:
            embedding = embedder.encode([task.text], batch_size=1)[0].tolist()
            result = EmbeddingResult(task.chunk_id, embedding)
            result_queue.put(result, block=True)
        except Exception as e:
            print(f"Worker {worker_id}: Error embedding chunk {task.chunk_id}: {e}")
            zero_embedding = [0.0] * embedder.embedding_dimension
            result = EmbeddingResult(task.chunk_id, zero_embedding)
            result_queue.put(result, block=True)
        
        task_queue.task_done()

def collect_results(result_queue: queue.Queue, num_chunks: int) -> List[List[float]]:
    """Collect embedding results and return in correct order."""
    embeddings = [None] * num_chunks
    completed = 0
    
    while completed < num_chunks:
        result = result_queue.get(block=True)
        if result.chunk_id < num_chunks:
            embeddings[result.chunk_id] = result.embedding
            completed += 1
            if completed % 100 == 0:
                print(f"Collected {completed}/{num_chunks} embeddings")
        result_queue.task_done()
    
    return embeddings

def run_producer_consumer_pipeline(
    sections: List[Dict],
    chunker: DocumentChunker,
    chunk_config: ChunkConfig,
    embedder: SentenceTransformer,
    use_headings: bool,
    markdown_file: str,
    num_embedding_workers: int = 4
) -> Tuple[List[str], List[str], List[Dict], Dict, List[List[float]]]:
    """
    Run the producer-consumer pipeline for chunking and embedding.
    
    Returns: (chunks, sources, metadata, page_map, embeddings)
    """
    task_queue = queue.Queue(maxsize=MAX_QUEUE_SIZE)
    result_queue = queue.Queue(maxsize=MAX_QUEUE_SIZE * 2)
    
    producer_result = {}
    def producer_wrapper():
        result = chunking_producer(
            sections, chunker, chunk_config, task_queue,
            use_headings, markdown_file
        )
        producer_result.update({
            'chunks': result[0],
            'sources': result[1], 
            'metadata': result[2],
            'page_map': result[3]
        })
    
    producer_thread = threading.Thread(target=producer_wrapper, daemon=True)
    producer_thread.start()
    
    consumer_threads = []
    for i in range(num_embedding_workers):
        thread = threading.Thread(
            target=embedding_consumer,
            args=(task_queue, result_queue, embedder, i),
            daemon=True
        )
        thread.start()
        consumer_threads.append(thread)
    
    producer_thread.join()
    
    chunks = producer_result['chunks']
    sources = producer_result['sources']
    metadata = producer_result['metadata']
    page_map = producer_result['page_map']
    
    print(f"Starting {num_embedding_workers} embedding workers...")
    embeddings = collect_results(result_queue, len(chunks))
    
    for thread in consumer_threads:
        thread.join(timeout=5.0)
    
    return chunks, sources, metadata, page_map, embeddings

# ------------------------ Main index builder -----------------------------

def build_index(
    markdown_file: str,
    *,
    chunker: DocumentChunker,
    chunk_config: ChunkConfig,
    embedding_model_path: str,
    artifacts_dir: os.PathLike,
    index_prefix: str,
    use_multiprocessing: bool = False,
    use_headings: bool = False,
    use_pipeline: bool = True,
    num_embedding_workers: int = 4
) -> None:
    """
    Extract sections, chunk, embed, and build both FAISS and BM25 indexes.
    """
    all_chunks: List[str] = []
    sources: List[str] = []
    metadata: List[Dict] = []

    # Extract sections from markdown. Exclude some with certain keywords.
    sections = extract_sections_from_markdown(
        markdown_file,
        exclusion_keywords=DEFAULT_EXCLUSION_KEYWORDS
    )

    if use_pipeline:
        print(f"Using producer-consumer pipeline with {num_embedding_workers} embedding workers...")
        embedder = SentenceTransformer(embedding_model_path)
        
        all_chunks, sources, metadata, final_map, embeddings_list = run_producer_consumer_pipeline(
            sections, chunker, chunk_config, embedder, use_headings, 
            markdown_file, num_embedding_workers
        )
        
        import numpy as np
        embeddings = np.array(embeddings_list, dtype=np.float32)
        
        output_file = artifacts_dir / f"{index_prefix}_page_to_chunk_map.json"
        temp_output_file = artifacts_dir / f"{index_prefix}_page_to_chunk_map.json.tmp"
        with open(temp_output_file, "w") as f:
            json.dump(final_map, f, indent=2)
        os.rename(temp_output_file, output_file)
        print(f"Saved page to chunk ID map: {output_file}")
        
    else:
        print("Using legacy sequential processing...")
        all_chunks: List[str] = []
        sources: List[str] = []
        metadata: List[Dict] = []

        page_to_chunk_ids = {}
        current_page = 1
        total_chunks = 0
        heading_stack = []

        for i, c in enumerate(sections):
            current_level = c.get('level', 1)

            chapter_num = c.get('chapter', 0)

            while heading_stack and heading_stack[-1][0] >= current_level:
                heading_stack.pop()
            
            if c['heading'] != "Introduction":
                heading_stack.append((current_level, c['heading']))

            path_list = [h[1] for h in heading_stack]
            full_section_path = " ".join(path_list)
            full_section_path = f"Chapter {chapter_num} " + full_section_path

            sub_chunks = chunker.chunk(c['content'])

            page_pattern = re.compile(r'--- Page (\d+) ---')

            for sub_chunk_id, sub_chunk in enumerate(sub_chunks):
                chunk_pages = set()

                fragments = page_pattern.split(sub_chunk)

                if fragments[0].strip():
                    page_to_chunk_ids.setdefault(current_page, set()).add(total_chunks+sub_chunk_id)
                    chunk_pages.add(current_page)

                for i in range(1, len(fragments), 2):
                    try:
                        new_page = int(fragments[i]) + 1

                        if fragments[i+1].strip():
                            page_to_chunk_ids.setdefault(new_page, set()).add(total_chunks + sub_chunk_id)
                            chunk_pages.add(new_page)
                        
                        current_page = new_page

                    except (IndexError, ValueError):
                        continue

                clean_chunk = re.sub(page_pattern, '', sub_chunk).strip()
                
                if c["heading"] == "Introduction":
                    continue
                
                meta = {
                    "filename": markdown_file,
                    "mode": chunk_config.to_string(),
                    "char_len": len(clean_chunk),
                    "word_len": len(clean_chunk.split()),
                    "section": c['heading'],
                    "section_path": full_section_path,
                    "text_preview": clean_chunk[:100],
                    "page_numbers": sorted(list(chunk_pages)),
                    "chunk_id": total_chunks + sub_chunk_id
                }

                if use_headings:
                    chunk_prefix = (
                        f"Description: {full_section_path} "
                        f"Content: "
                    )
                else:
                    chunk_prefix = ""

                all_chunks.append(chunk_prefix+clean_chunk)
                sources.append(markdown_file)
                metadata.append(meta)

            total_chunks += len(sub_chunks)

        final_map = {}
        for page, id_set in page_to_chunk_ids.items():
            final_map[page] = sorted(list(id_set))

        print(f"Embedding {len(all_chunks):,} chunks with {pathlib.Path(embedding_model_path).stem} ...")
        embedder = SentenceTransformer(embedding_model_path)

        if use_multiprocessing:
            print("Starting multi-process pool for embeddings...")
            pool = embedder.start_multi_process_pool(workers=4)
            try:
                embeddings = embedder.encode_multi_process(
                    all_chunks, 
                    pool, 
                    batch_size=32
                )
            finally:
                embedder.stop_multi_process_pool(pool)
        else:
            embeddings = embedder.encode(
                all_chunks, 
                batch_size=8, 
                show_progress_bar=True,
                convert_to_numpy=True 
            )

    # Save page-to-chunk map (only if not using pipeline, as pipeline handles this)
    if not use_pipeline:
        output_file = artifacts_dir / f"{index_prefix}_page_to_chunk_map.json"
        temp_output_file = artifacts_dir / f"{index_prefix}_page_to_chunk_map.json.tmp"
        with open(temp_output_file, "w") as f:
            json.dump(final_map, f, indent=2)
        os.rename(temp_output_file, output_file)
        print(f"Saved page to chunk ID map: {output_file}")

    # Step 3: Build FAISS index
    print(f"Building FAISS index for {len(all_chunks):,} chunks...")
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    
    # Atomic write: write to temporary file first, then rename
    temp_faiss_path = artifacts_dir / f"{index_prefix}.faiss.tmp"
    final_faiss_path = artifacts_dir / f"{index_prefix}.faiss"
    faiss.write_index(index, str(temp_faiss_path))
    os.rename(temp_faiss_path, final_faiss_path)
    print(f"FAISS Index built successfully: {index_prefix}.faiss")

    # Step 4: Build BM25 index
    print(f"Building BM25 index for {len(all_chunks):,} chunks...")
    tokenized_chunks = [preprocess_for_bm25(chunk) for chunk in all_chunks]
    bm25_index = BM25Okapi(tokenized_chunks)
    temp_bm25_path = artifacts_dir / f"{index_prefix}_bm25.pkl.tmp"
    final_bm25_path = artifacts_dir / f"{index_prefix}_bm25.pkl"
    with open(temp_bm25_path, "wb") as f:
        pickle.dump(bm25_index, f)
    os.rename(temp_bm25_path, final_bm25_path)
    print(f"BM25 Index built successfully: {index_prefix}_bm25.pkl")

    # Step 5: Dump index artifacts
    temp_chunks_path = artifacts_dir / f"{index_prefix}_chunks.pkl.tmp"
    final_chunks_path = artifacts_dir / f"{index_prefix}_chunks.pkl"
    with open(temp_chunks_path, "wb") as f:
        pickle.dump(all_chunks, f)
    os.rename(temp_chunks_path, final_chunks_path)
    
    temp_sources_path = artifacts_dir / f"{index_prefix}_sources.pkl.tmp"
    final_sources_path = artifacts_dir / f"{index_prefix}_sources.pkl"
    with open(temp_sources_path, "wb") as f:
        pickle.dump(sources, f)
    os.rename(temp_sources_path, final_sources_path)
    
    temp_meta_path = artifacts_dir / f"{index_prefix}_meta.pkl.tmp"
    final_meta_path = artifacts_dir / f"{index_prefix}_meta.pkl"
    with open(temp_meta_path, "wb") as f:
        pickle.dump(metadata, f)
    os.rename(temp_meta_path, final_meta_path)
    print(f"Saved all index artifacts with prefix: {index_prefix}")

# ------------------------ Helper functions ------------------------------

def preprocess_for_bm25(text: str) -> list[str]:
    """
    Simplifies text to keep only letters, numbers, underscores, hyphens,
    apostrophes, plus, and hash — suitable for BM25 tokenization.
    """
    # Convert to lowercase
    text = text.lower()

    # Keep only allowed characters
    text = re.sub(r"[^a-z0-9_'#+-]", " ", text)

    # Split by whitespace
    tokens = text.split()

    return tokens
