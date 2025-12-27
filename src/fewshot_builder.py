"""
Few-shot 예시 빌더

train.csv에서 TP 케이스들을 선별하여 few-shot 예시로 활용
"""

import pandas as pd
from typing import List, Dict, Tuple
import random


class FewShotBuilder:
    """Few-shot 예시 생성기"""

    def __init__(self, train_csv_path: str, max_examples: int = 15):
        """
        Args:
            train_csv_path: train.csv 경로
            max_examples: 최대 예시 개수 (토큰 제한 고려)
        """
        self.train_df = pd.read_csv(train_csv_path)
        self.max_examples = max_examples

        # 오류 유형별로 그룹화
        self.examples_by_type = self._group_by_type()

    def _group_by_type(self) -> Dict[str, List[Tuple[str, str]]]:
        """오류 유형별로 예시 그룹화"""
        groups = {}

        for _, row in self.train_df.iterrows():
            error_type = row['type']
            err_sentence = row['err_sentence']
            cor_sentence = row['cor_sentence']

            if error_type not in groups:
                groups[error_type] = []

            groups[error_type].append((err_sentence, cor_sentence))

        return groups

    def get_diverse_examples(self, n: int = None) -> List[Tuple[str, str]]:
        """
        다양한 오류 유형에서 균형있게 예시 선택

        Args:
            n: 선택할 예시 개수 (기본값: self.max_examples)

        Returns:
            [(오류문장, 정답문장), ...] 리스트
        """
        if n is None:
            n = self.max_examples

        examples = []
        error_types = list(self.examples_by_type.keys())

        # 각 유형에서 순차적으로 선택
        type_idx = 0
        while len(examples) < n:
            error_type = error_types[type_idx % len(error_types)]
            type_examples = self.examples_by_type[error_type]

            if type_examples:
                # 아직 선택되지 않은 예시 중 선택
                available = [ex for ex in type_examples if ex not in examples]
                if available:
                    # 짧은 문장 우선 선택 (토큰 절약)
                    available.sort(key=lambda x: len(x[0]))
                    examples.append(available[0])

            type_idx += 1

            # 모든 유형을 다 돌았는데도 예시가 부족하면 중단
            if type_idx >= len(error_types) * 3:
                break

        return examples[:n]

    def get_compact_examples(self, n: int = None) -> List[Tuple[str, str]]:
        """
        짧은 문장 위주로 예시 선택 (토큰 절약)

        Args:
            n: 선택할 예시 개수

        Returns:
            [(오류문장, 정답문장), ...] 리스트
        """
        if n is None:
            n = self.max_examples

        # 모든 예시를 길이순으로 정렬
        all_examples = []
        for examples in self.examples_by_type.values():
            all_examples.extend(examples)

        # 길이순 정렬 (짧은 것부터)
        all_examples.sort(key=lambda x: len(x[0]))

        # 중복 제거하면서 선택
        selected = []
        seen = set()

        for err, cor in all_examples:
            if len(selected) >= n:
                break

            # 너무 긴 문장은 제외 (200자 이상)
            if len(err) > 200:
                continue

            if err not in seen:
                selected.append((err, cor))
                seen.add(err)

        return selected

    def format_examples(self, examples: List[Tuple[str, str]]) -> str:
        """
        Few-shot 예시를 프롬프트 형식으로 변환

        Args:
            examples: [(오류문장, 정답문장), ...] 리스트

        Returns:
            포맷된 문자열
        """
        formatted = []

        for i, (err, cor) in enumerate(examples, 1):
            formatted.append(f"예시 {i}:")
            formatted.append(f"입력: {err}")
            formatted.append(f"출력: {cor}")
            formatted.append("")

        return "\n".join(formatted)

    def build_fewshot_prompt(self, method: str = 'compact', n: int = None) -> str:
        """
        Few-shot 프롬프트 생성

        Args:
            method: 'diverse' 또는 'compact'
            n: 예시 개수

        Returns:
            Few-shot 예시 문자열
        """
        if method == 'diverse':
            examples = self.get_diverse_examples(n)
        else:
            examples = self.get_compact_examples(n)

        return self.format_examples(examples)
