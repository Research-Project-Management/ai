"""Re-export of BaseStore-backed SpaceMemory implementation."""

from ai.shared.contracts.memory import StoreSpaceMemory, memory_to_prompt_dict

__all__ = ["StoreSpaceMemory", "memory_to_prompt_dict"]
