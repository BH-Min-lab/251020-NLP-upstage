"""
하이브리드 교정기 (Hybrid Corrector)

Rule-based + LLM 결합

전략:
1. 규칙 기반 전처리 (빠르고 정확)
2. 남은 오류 LLM 교정 (유연성)
3. 최대 2회 API 호출 (제약 준수)
"""

from typing import List, Dict, Tuple, Optional
from .solar_client import SolarClient
from .rule_manager import RuleManager
from .fewshot_builder import FewShotBuilder


class HybridCorrector:
    """하이브리드 교정기 (Rule + LLM + Few-shot)"""

    def __init__(
        self,
        solar_client: SolarClient,
        rule_manager: RuleManager,
        fewshot_examples: str = None
    ):
        """
        Args:
            solar_client: Solar API 클라이언트
            rule_manager: 규칙 관리자
            fewshot_examples: Few-shot 예시 문자열 (선택적)
        """
        self.client = solar_client
        self.rules = rule_manager
        self.fewshot_examples = fewshot_examples

    def correct(self, text: str, verbose: bool = False) -> str:
        """
        하이브리드 교정

        1. 규칙 기반 전처리
        2. LLM 교정 (1회)
        3. 검증 (1회) - 선택적

        Args:
            text: 교정할 텍스트
            verbose: 상세 로그

        Returns:
            교정된 텍스트
        """
        if not text or not text.strip():
            return text

        try:
            # Step 1: 규칙 기반 교정
            if verbose:
                print(f"\n[Step 1] 규칙 기반 전처리")

            rule_corrected, rule_changes = self.rules.apply_rules(text, verbose)

            if verbose:
                if rule_changes:
                    print(f"  - 규칙 적용: {len(rule_changes)}개")
                    for src, tgt in rule_changes[:3]:
                        print(f"    • {src} → {tgt}")
                else:
                    print(f"  - 규칙 적용: 없음")

            # Step 2: LLM 교정 (규칙으로 못 잡은 오류)
            if verbose:
                print(f"\n[Step 2] LLM 교정 (남은 오류)")

            llm_corrected = self._llm_correct(rule_corrected, verbose)

            # Step 3: 검증 (변경이 크면 검증)
            if llm_corrected != rule_corrected:
                if verbose:
                    print(f"\n[Step 3] 변경 검증")

                # 간단 검증: 길이 변화가 20% 이상이면 의심
                len_diff = abs(len(llm_corrected) - len(rule_corrected)) / len(rule_corrected)
                if len_diff > 0.2:
                    if verbose:
                        print(f"  - 길이 변화 {len_diff*100:.1f}% → 원본 유지")
                    return rule_corrected

            return llm_corrected

        except Exception as e:
            print(f"[오류] 교정 실패: {e}")
            return text

    def _llm_correct(self, text: str, verbose: bool) -> str:
        """
        LLM 교정 (1회 API 호출) - Few-shot 학습 적용

        Args:
            text: 교정할 텍스트
            verbose: 상세 로그

        Returns:
            교정된 텍스트
        """
        # Few-shot 프롬프트 구성
        system_prompt = """당신은 대한민국 국립국어원 소속 한국어 맞춤법 교정 전문가입니다.

# 교정 규칙
1. 조사 오류 (로서/로써, ~에/~에게, ~의/~은)
2. 어미 오류 (~치 → ~지, ~ㄹ려고 → ~려고)
3. 띄어쓰기 (못+동사, 숫자+단위)
4. 사이시옷 (고갯길, 맷돌, 윗층, 머릿기름)
5. 표준어 (금새→금세, 아니오→아니요, 눈깜빡할→눈깜짝할)
6. 품사 활용 (~자 → ~어서/~아서)
7. 띄어쓰기 숫자 (20~30만원 → 20만~30만 원)

# 절대 금지
- 의미 변경 금지
- 정보 추가/삭제 금지
- 문장 구조 대폭 변경 금지
- 불필요한 띄어쓰기 변경 금지

# 출력
교정된 문장만 출력하세요. 설명 절대 금지.
"""

        # Few-shot 예시가 있으면 추가
        if self.fewshot_examples:
            system_prompt += "\n\n# 교정 예시\n" + self.fewshot_examples

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"{text}"}
        ]

        response = self.client.chat(messages, temperature=0.1, max_tokens=512)

        # 후처리 (메타 정보 제거)
        corrected = self._clean_output(response)

        if verbose:
            if corrected != text:
                print(f"  - LLM 변경: 있음")
                # 차이 표시 (간단히)
                if len(corrected) < 100:
                    print(f"    원본: {text}")
                    print(f"    교정: {corrected}")
            else:
                print(f"  - LLM 변경: 없음")

        return corrected

    def _clean_output(self, text: str) -> str:
        """
        LLM 출력 정리

        설명, 주석, 메타 정보 제거

        Args:
            text: LLM 출력

        Returns:
            정리된 텍스트
        """
        lines = text.strip().split('\n')

        # 메타 정보 키워드
        meta_keywords = [
            "교정 결과:", "최종 출력:", "출력:", "문장:",
            "※", "---", "**", "수정 사항", "변경 사항"
        ]

        # 메타 정보가 아닌 줄만 추출
        clean_lines = []
        for line in lines:
            line = line.strip()
            if not line:
                continue

            # 메타 키워드 포함 여부
            has_meta = any(keyword in line for keyword in meta_keywords)
            if not has_meta:
                clean_lines.append(line)

        # 가장 긴 줄 선택 (보통 본문)
        if clean_lines:
            return max(clean_lines, key=len)

        # 실패 시 원본 반환
        return text.strip()

    def correct_batch(
        self,
        texts: List[str],
        verbose: bool = False
    ) -> List[str]:
        """
        배치 교정

        Args:
            texts: 교정할 텍스트 리스트
            verbose: 상세 로그

        Returns:
            교정된 텍스트 리스트
        """
        results = []

        for idx, text in enumerate(texts):
            if verbose:
                print(f"\n{'='*80}")
                print(f"[{idx+1}/{len(texts)}]")

            corrected = self.correct(text, verbose)
            results.append(corrected)

        return results