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
from datetime import datetime
from typing import List, Dict, Tuple, Optional

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from src.embedder import SentenceTransformer

from src.preprocessing.chunking import DocumentChunker, ChunkConfig
from src.preprocessing.extraction import extract_sections_from_markdown

# ----- runtime parallelism knobs (avoid oversubscription) -----
# os.environ["TOKENIZERS_PARALLELISM"] = "false"
# os.environ["OMP_NUM_THREADS"] = "1"
# os.environ["OPENBLAS_NUM_THREADS"] = "1"
# os.environ["MKL_NUM_THREADS"] = "1"
# os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
# os.environ["NUMEXPR_NUM_THREADS"] = "1"

# Default keywords to exclude sections
DEFAULT_EXCLUSION_KEYWORDS = ['questions', 'exercises', 'summary', 'references']

# Producer-consumer pipeline configuration
EMBEDDING_BATCH_SIZE = 1024  # Chunks per embedding batch
MAX_QUEUE_SIZE = 4000  # Maximum chunks in queue before producer waits


def _ensure_artifacts_dir(artifacts_dir: pathlib.Path) -> pathlib.Path:
    artifacts_dir = pathlib.Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    return artifacts_dir


def _checkpoint_path(artifacts_dir: pathlib.Path, index_prefix: str) -> pathlib.Path:
    return pathlib.Path(artifacts_dir) / f"{index_prefix}_checkpoint.json"


def _build_log_path(artifacts_dir: pathlib.Path, index_prefix: str) -> pathlib.Path:
    return pathlib.Path(artifacts_dir) / f"{index_prefix}_build.log"


def _write_json_atomic(target_path: pathlib.Path, data: Dict) -> None:
    temp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(temp_path, target_path)


def _save_pickle_atomic(path: pathlib.Path, obj: object) -> None:
    temp_path = path.parent / f"{path.name}.tmp"
    with open(temp_path, "wb") as f:
        pickle.dump(obj, f)
    os.replace(temp_path, path)


def _write_build_log(artifacts_dir: pathlib.Path, index_prefix: str, event: str, details: Optional[Dict] = None) -> None:
    artifacts_dir = _ensure_artifacts_dir(artifacts_dir)
    log_path = _build_log_path(artifacts_dir, index_prefix)
    details = details or {}
    line = f"{datetime.now().isoformat()} {event} {json.dumps(details, default=str)}\n"
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(line)


def load_checkpoint(path: pathlib.Path) -> Dict[str, object]:
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}


def save_checkpoint(artifacts_dir: pathlib.Path, index_prefix: str, stage: str, details: Optional[Dict] = None) -> None:
    artifacts_dir = _ensure_artifacts_dir(artifacts_dir)
    checkpoint_path = _checkpoint_path(artifacts_dir, index_prefix)
    checkpoint = load_checkpoint(checkpoint_path)
    checkpoint["stage"] = stage
    checkpoint["updated_at"] = datetime.now().isoformat()
    checkpoint.setdefault("history", []).append({
        "stage": stage,
        "timestamp": checkpoint["updated_at"],
        "details": details or {}
    })
    if details:
        checkpoint.update(details)
    _write_json_atomic(checkpoint_path, checkpoint)
    _write_build_log(artifacts_dir, index_prefix, f"checkpoint:{stage}", details)


def _load_pickle(path: pathlib.Path):
    with open(path, "rb") as f:
        return pickle.load(f)


def _load_json(path: pathlib.Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_numpy_atomic(path: pathlib.Path, array: np.ndarray) -> None:
    temp_path = pathlib.Path(str(path) + ".tmp")
    np.save(str(temp_path), array)
    temp_npy = pathlib.Path(str(temp_path) + ".npy")
    os.replace(temp_npy, path)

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
            
            current_safe_id = len(all_chunks)
            
            meta = {
                "filename": markdown_file,
                "mode": chunk_config.to_string(),
                "char_len": len(clean_chunk),
                "word_len": len(clean_chunk.split()),
                "section": c['heading'],
                "section_path": full_section_path,
                "text_preview": clean_chunk[:100],
                "page_numbers": sorted(list(chunk_pages)),
                "chunk_id": current_safe_id
            }
            
            if use_headings:
                chunk_prefix = f"Description: {full_section_path} Content: "
            else:
                chunk_prefix = ""
            
            final_chunk = chunk_prefix + clean_chunk
            
            all_chunks.append(final_chunk)
            sources.append(markdown_file)
            metadata.append(meta)
            
            task = ChunkTask(current_safe_id, final_chunk, meta) 
            task_queue.put(task, block=True)
        
        total_chunks += len(sub_chunks)
    
    task_queue.put(None, block=True)
    
    final_map = {}
    for page, id_set in page_to_chunk_ids.items():
        final_map[page] = sorted(list(id_set))
    
    return all_chunks, sources, metadata, final_map

def embedding_consumer(
    task_queue: queue.Queue,
    result_queue: queue.Queue,
    embedding_model_path: str,
    worker_id: int
):
    """Consumer thread: Micro-batches chunks"""
    
    embedder = SentenceTransformer(embedding_model_path)
    
    while True:
        batch_tasks = []
        
        first_task = task_queue.get()
        if first_task is None:
            task_queue.put(None)
            break
        batch_tasks.append(first_task)
        
        while len(batch_tasks) < EMBEDDING_BATCH_SIZE:
            try:
                next_task = task_queue.get_nowait() 
                if next_task is None:
                    task_queue.put(None)
                    break
                batch_tasks.append(next_task)
            except queue.Empty:
                break
                
        texts_to_embed = [t.text for t in batch_tasks]
        
        try:
            embeddings = embedder.encode(texts_to_embed, batch_size=len(texts_to_embed))
            
            for i, task in enumerate(batch_tasks):
                result = EmbeddingResult(task.chunk_id, embeddings[i].tolist())
                result_queue.put(result, block=True)
                
        except Exception as e:
            print(f"Worker {worker_id}: Error embedding batch: {e}")
            zero_embedding = [0.0] * embedder.get_sentence_embedding_dimension()
            for task in batch_tasks:
                result_queue.put(EmbeddingResult(task.chunk_id, zero_embedding), block=True)
        
        for _ in batch_tasks:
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
    embedding_model_path: str, # Changed from embedder: SentenceTransformer
    use_headings: bool,
    markdown_file: str,
    num_embedding_workers: int = 4
) -> Tuple[List[str], List[str], List[Dict], Dict, List[List[float]]]:
    """
    Run the producer-consumer pipeline for chunking and embedding.
    """
    task_queue = queue.Queue(maxsize=MAX_QUEUE_SIZE)
    result_queue = queue.Queue(maxsize = 0)
    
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
            args=(task_queue, result_queue, embedding_model_path, i),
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
    artifacts_dir = _ensure_artifacts_dir(pathlib.Path(artifacts_dir))
    checkpoint_path = _checkpoint_path(artifacts_dir, index_prefix)
    checkpoint = load_checkpoint(checkpoint_path)
    stage = checkpoint.get("stage", "start")

    chunk_path = artifacts_dir / f"{index_prefix}_chunks.pkl"
    sources_path = artifacts_dir / f"{index_prefix}_sources.pkl"
    meta_path = artifacts_dir / f"{index_prefix}_meta.pkl"
    page_map_path = artifacts_dir / f"{index_prefix}_page_to_chunk_map.json"
    embeddings_path = artifacts_dir / f"{index_prefix}_embeddings.npy"
    faiss_path = artifacts_dir / f"{index_prefix}.faiss"
    bm25_path = artifacts_dir / f"{index_prefix}_bm25.pkl"

    _write_build_log(artifacts_dir, index_prefix, "build_started", {"stage": stage})

    # Early exit if completely done
    if stage == "artifacts_saved" and faiss_path.exists() and bm25_path.exists():
        print(f"Checkpoint indicates complete index; skipping build for {index_prefix}.")
        return

    # ---------------------------------------------------------
    # STATE 1: Load or Generate Chunks & Embeddings
    # ---------------------------------------------------------
    all_chunks = []
    embeddings = None

    # Try to load existing data from disk
    if chunk_path.exists() and embeddings_path.exists():
        print("Loading saved chunks and embeddings from disk...")
        all_chunks = _load_pickle(chunk_path)
        embeddings = np.load(str(embeddings_path), allow_pickle=False)
        
    else:
        print("Extracting sections from markdown...")
        sections = extract_sections_from_markdown(markdown_file, exclusion_keywords=DEFAULT_EXCLUSION_KEYWORDS)

        if use_pipeline:
            print(f"Executing Multi-GPU Pipeline with {num_embedding_workers} workers...")
            all_chunks, sources, metadata, final_map, embeddings_list = run_producer_consumer_pipeline(
                sections, chunker, chunk_config, embedding_model_path, use_headings, markdown_file, num_embedding_workers
            )
            embeddings = np.array(embeddings_list, dtype=np.float32)
            
        else:
            print("Executing Legacy Sequential Generation...")
            temp_queue = queue.Queue()
            all_chunks, sources, metadata, final_map = chunking_producer(
                sections, chunker, chunk_config, temp_queue, use_headings, markdown_file
            )
            while not temp_queue.empty(): temp_queue.get_nowait()
            
            print(f"Embedding {len(all_chunks):,} chunks...")
            embedder = SentenceTransformer(embedding_model_path)
            if use_multiprocessing:
                pool = embedder.start_multi_process_pool(workers=4)
                try:
                    embeddings = embedder.encode_multi_process(all_chunks, pool, batch_size=EMBEDDING_BATCH_SIZE)
                finally:
                    embedder.stop_multi_process_pool(pool)
            else:
                embeddings = embedder.encode(all_chunks, batch_size=EMBEDDING_BATCH_SIZE, convert_to_numpy=True)

        # Save all base artifacts atomically
        print("Saving chunks and embeddings to disk...")
        _save_pickle_atomic(chunk_path, all_chunks)
        _save_pickle_atomic(sources_path, sources)
        _save_pickle_atomic(meta_path, metadata)
        _write_json_atomic(page_map_path, final_map)
        _save_numpy_atomic(embeddings_path, embeddings) # Saved BEFORE checkpointing!

        save_checkpoint(artifacts_dir, index_prefix, "embeddings_created")

    # ---------------------------------------------------------
    # STATE 2: Build FAISS
    # ---------------------------------------------------------
    if not faiss_path.exists():
        print(f"Building FAISS index for {len(all_chunks):,} chunks...")
        dim = embeddings.shape[1]
        index = faiss.IndexFlatL2(dim)
        index.add(embeddings)

        temp_faiss_path = artifacts_dir / f"{index_prefix}.faiss.tmp"
        faiss.write_index(index, str(temp_faiss_path))
        os.replace(temp_faiss_path, faiss_path)
        print(f"FAISS Index built successfully.")
        save_checkpoint(artifacts_dir, index_prefix, "faiss_saved")
    else:
        print(f"FAISS already exists, skipping...")

    # ---------------------------------------------------------
    # STATE 3: Build BM25
    # ---------------------------------------------------------
    if not bm25_path.exists():
        print(f"Building BM25 index for {len(all_chunks):,} chunks...")
        tokenized_chunks = [preprocess_for_bm25(chunk) for chunk in all_chunks]
        bm25_index = BM25Okapi(tokenized_chunks)
        
        temp_bm25_path = artifacts_dir / f"{index_prefix}_bm25.pkl.tmp"
        with open(temp_bm25_path, "wb") as f:
            pickle.dump(bm25_index, f)
        os.replace(temp_bm25_path, bm25_path)
        print(f"BM25 Index built successfully.")
        save_checkpoint(artifacts_dir, index_prefix, "bm25_saved")
    else:
        print(f"BM25 already exists, skipping...")

    # ---------------------------------------------------------
    # COMPLETE
    # ---------------------------------------------------------
    save_checkpoint(artifacts_dir, index_prefix, "artifacts_saved")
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