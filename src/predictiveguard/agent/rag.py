import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from threading import Lock

import numpy as np

from predictiveguard.agent.manual import INDEX_MARKERS, Manual

BATCH_SIZE = 16
MAX_TOKENS = 256
MAX_CANDIDATES = 16
SEMANTIC_MINIMUM = 0.75
FOLLOW_UP = re.compile(r"^\s*а\b|\b(?:это|этот|этого|этой|его|её|там|они|их)\b", re.I)
ASSESSMENT_CONTEXT = {
    "failure": "Диагностика неполадки, причины тревог и проверки оборудования.",
    "no_failure": "Плановое обслуживание, профилактические проверки оборудования.",
}


class EmbeddingError(RuntimeError):
    pass


class E5Encoder:
    def __init__(self, model_dir: Path, threads: int):
        self.model_dir = model_dir
        self.threads = threads
        self.lock = Lock()
        self.session = None

    def load(self):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        ort.disable_telemetry_events()
        tokenizer = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))
        tokenizer.enable_truncation(max_length=MAX_TOKENS)
        tokenizer.enable_padding(pad_id=tokenizer.token_to_id("<pad>"), pad_token="<pad>")

        options = ort.SessionOptions()
        options.intra_op_num_threads = self.threads
        options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        session = ort.InferenceSession(
            str(self.model_dir / "model.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.tokenizer = tokenizer
        self.input_names = {item.name for item in session.get_inputs()}
        self.session = session

    def encode(self, texts: Sequence[str], *, query=False) -> np.ndarray:
        try:
            return self._encode(texts, query=query)
        except Exception as exc:
            raise EmbeddingError("Не удалось выполнить семантический поиск.") from exc

    def _encode(self, texts: Sequence[str], *, query: bool) -> np.ndarray:
        prefix = "query: " if query else "passage: "
        with self.lock:
            if self.session is None:
                self.load()
            vectors = []
            for start in range(0, len(texts), BATCH_SIZE):
                batch = [prefix + text for text in texts[start : start + BATCH_SIZE]]
                tokens = self.tokenizer.encode_batch(batch)
                inputs = {
                    "input_ids": np.asarray([item.ids for item in tokens], dtype=np.int64),
                    "attention_mask": np.asarray(
                        [item.attention_mask for item in tokens], dtype=np.int64
                    ),
                }
                if "token_type_ids" in self.input_names:
                    inputs["token_type_ids"] = np.asarray(
                        [item.type_ids for item in tokens], dtype=np.int64
                    )
                hidden = self.session.run(["last_hidden_state"], inputs)[0]
                mask = inputs["attention_mask"][..., None].astype(np.float32)
                pooled = (hidden * mask).sum(axis=1, dtype=np.float32) / mask.sum(
                    axis=1, dtype=np.float32
                )
                norm = np.linalg.norm(pooled, axis=1, keepdims=True).clip(min=1e-12)
                vectors.append(pooled / norm)
        return np.concatenate(vectors)


class IndexedManual:
    def __init__(self, manual: Manual, encoder: E5Encoder):
        self.manual = manual
        self.filename = manual.filename
        self.encoder = encoder
        self.vectors = encoder.encode([passage.text for passage in manual.passages])
        self.index_penalties = np.asarray(
            [
                min(0.05, 0.003 * len(INDEX_MARKERS.findall(passage.text.casefold())))
                for passage in manual.passages
            ],
            dtype=np.float32,
        )

    def search(self, question: str, prediction: str | None = None, *, previous_question=""):
        follow_up = previous_question and FOLLOW_UP.search(question)
        query = f"{previous_question}\n{question}" if follow_up else question
        semantic_query = " ".join(
            part for part in (query, ASSESSMENT_CONTEXT.get(prediction)) if part
        )
        queries = [semantic_query, previous_question] if follow_up else [semantic_query]
        similarities = self.vectors @ self.encoder.encode(queries, query=True).T
        scores = similarities[:, 0]
        if follow_up:
            scores = (2 * scores + similarities[:, 1]) / 3
        lexical = self.manual.keyword_scores(query, prediction)

        scores -= self.index_penalties
        dense_order = np.argsort(-scores, kind="stable")[:MAX_CANDIDATES]
        dense = [int(index) for index in dense_order if scores[index] >= SEMANTIC_MINIMUM]
        keywords = sorted(lexical, key=lexical.__getitem__, reverse=True)[:MAX_CANDIDATES]

        combined = Counter()
        for weight, ranked in ((1.0, dense), (0.75, keywords)):
            for rank, index in enumerate(ranked, 1):
                combined[index] += weight / (6 + rank)
        ranked = [index for index, _ in combined.most_common()]
        anchor = None
        if follow_up and dense:
            anchor = dense[0]
        elif keywords and lexical[keywords[0]] >= 8:
            anchor = keywords[0]
        if anchor is not None:
            ranked.remove(anchor)
            ranked.insert(0, anchor)
        return self.manual.sources(ranked)
