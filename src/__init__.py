"""
Meta-Training 기반 한국어 맞춤법 교정 시스템

핵심 아이디어:
- train.csv의 original_target_part → golden_target_part에서 직접 규칙 추출
- 빈도 기반 규칙 라이브러리 구축
- Rule-based + LLM 하이브리드 교정
"""

from .solar_client import SolarClient
from .rule_extractor import RuleExtractor
from .rule_manager import RuleManager
from .hybrid_corrector import HybridCorrector
from .fewshot_builder import FewShotBuilder

__all__ = [
    "SolarClient",
    "RuleExtractor",
    "RuleManager",
    "HybridCorrector",
    "FewShotBuilder"
]