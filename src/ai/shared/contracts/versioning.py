"""Schema-version vocabulary for contracts crossing persistence or process seams."""

from typing import Final, Literal

ContractSchemaVersion = Literal["1"]
CURRENT_CONTRACT_SCHEMA_VERSION: Final[ContractSchemaVersion] = "1"

__all__ = ["CURRENT_CONTRACT_SCHEMA_VERSION", "ContractSchemaVersion"]
