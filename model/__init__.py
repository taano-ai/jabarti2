"""
jabarti_llm -- a bilingual (Arabic + English) GPT, built from scratch.
"""
from .config import GenerationConfig, ModelConfig, TrainingConfig
from .chat import ChatDataset, chat_collate_fn, format_chat
from .collate import collate_fn
from .dataset import PackedDataset

from .generate import generate, generate_ids
from .gpt import GPT
from .feed_forward import FeedForward
from .embedding import InputEmbedding
from .attention import MultiHeadAttention
from .block import TransformerBlock

from .trainer import Trainer
from .freeze import freeze_all, unfreeze_tail
from .checkpoint import load_checkpoint, model_config_from_checkpoint, save_checkpoint
from .tracking import Tracker

__version__ = "0.1.0"

__all__ = [
    "GPT",
    "ChatDataset",
    "FeedForward",
    "GenerationConfig",
    "InputEmbedding",
    "LoRALinear",
    "ModelConfig",
    "MultiHeadAttention",
    "PackedDataset",
    "Tokenizer",
    "Tracker",
    "Trainer",
    "TrainingConfig",
    "TransformerBlock",
    "apply_lora",
    "chat_collate_fn",
    "collate_fn",
    "format_chat",
    "freeze_all",
    "generate",
    "generate_ids",
    "load_checkpoint",
    "merge_lora",
    "model_config_from_checkpoint",
    "save_checkpoint",
    "unfreeze_tail"
]
