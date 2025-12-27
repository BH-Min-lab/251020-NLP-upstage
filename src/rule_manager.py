"""
규칙 관리자 (Rule Manager)

rules_library.json 로드 및 적용

핵심:
1. 규칙 로드 및 인덱싱
2. 직접 문자열 매칭으로 교정
3. 빠른 검색을 위한 인덱스 구조
"""

import json
from typing import List, Dict, Tuple, Optional


class RuleManager:
    """규칙 관리자 (Rule-based Correction)"""

    def __init__(self, rules_json_path: str):
        """
        Args:
            rules_json_path: rules_library.json 경로
        """
        self.rules = self._load_rules(rules_json_path)
        self.index = self._build_index()

        print(f"[규칙 로드] {len(self.rules)}개 유형, {self._count_total_rules()}개 규칙")

    def _load_rules(self, rules_json_path: str) -> Dict[str, List[Dict]]:
        """
        규칙 JSON 로드

        Returns:
            {
                "조사오류": [
                    {
                        "source_pattern": "친구에",
                        "target_pattern": "친구에게",
                        "frequency": 5,
                        "rule_desc": "..."
                    },
                    ...
                ],
                ...
            }
        """
        with open(rules_json_path, 'r', encoding='utf-8') as f:
            return json.load(f)

    def _build_index(self) -> Dict[str, str]:
        """
        빠른 검색을 위한 인덱스 구축

        Returns:
            {source_pattern: target_pattern, ...}

        Note: 중복 시 빈도 높은 것 우선
        """
        index = {}

        # 모든 규칙을 하나의 딕셔너리로 병합 (빈도순)
        all_rules = []
        for error_type, rules in self.rules.items():
            for rule in rules:
                all_rules.append((
                    rule['source_pattern'],
                    rule['target_pattern'],
                    rule['frequency']
                ))

        # 빈도 높은 순으로 정렬
        all_rules.sort(key=lambda x: x[2], reverse=True)

        # 인덱스 구축 (빈도 높은 것이 우선)
        for source, target, freq in all_rules:
            if source not in index:
                index[source] = target

        return index

    def _count_total_rules(self) -> int:
        """전체 규칙 개수"""
        return sum(len(rules) for rules in self.rules.values())

    def apply_rules(
        self,
        text: str,
        verbose: bool = False
    ) -> Tuple[str, List[Tuple[str, str]]]:
        """
        규칙 기반 교정

        Args:
            text: 교정할 텍스트
            verbose: 상세 로그

        Returns:
            (교정된 텍스트, [(원본, 교정), ...])
        """
        corrections = []
        result = text

        # 인덱스의 모든 패턴 적용 (긴 패턴 우선)
        sorted_patterns = sorted(
            self.index.items(),
            key=lambda x: len(x[0]),
            reverse=True
        )

        for source_pattern, target_pattern in sorted_patterns:
            if source_pattern in result:
                # 교정 적용
                result = result.replace(source_pattern, target_pattern)
                corrections.append((source_pattern, target_pattern))

                if verbose:
                    print(f"  [규칙 적용] {source_pattern} → {target_pattern}")

        return result, corrections

    def get_rules_by_type(self, error_type: str) -> List[Dict]:
        """
        특정 오류 유형의 규칙 가져오기

        Args:
            error_type: 오류 유형 (예: "조사오류")

        Returns:
            규칙 리스트
        """
        return self.rules.get(error_type, [])

    def get_all_types(self) -> List[str]:
        """모든 오류 유형 가져오기"""
        return list(self.rules.keys())

    def get_stats(self) -> Dict:
        """
        규칙 라이브러리 통계

        Returns:
            {
                "total_types": 20,
                "total_rules": 150,
                "top_types": [("조사오류", 30), ("맞춤법", 25), ...],
                "top_patterns": [("금새", "금세", 15), ...]
            }
        """
        # 유형별 규칙 개수
        type_counts = {
            error_type: len(rules)
            for error_type, rules in self.rules.items()
        }

        # 상위 유형
        top_types = sorted(type_counts.items(), key=lambda x: x[1], reverse=True)

        # 상위 패턴 (빈도순)
        all_patterns = []
        for error_type, rules in self.rules.items():
            for rule in rules:
                all_patterns.append((
                    rule['source_pattern'],
                    rule['target_pattern'],
                    rule['frequency']
                ))

        top_patterns = sorted(all_patterns, key=lambda x: x[2], reverse=True)[:20]

        return {
            "total_types": len(self.rules),
            "total_rules": self._count_total_rules(),
            "top_types": top_types[:10],
            "top_patterns": top_patterns
        }