"""
규칙 추출기 (Rule Extractor)

train.csv의 original_target_part → golden_target_part에서 직접 규칙 추출

핵심:
1. (type, original, golden) 그룹핑 및 빈도 계산
2. 빈도 높은 패턴을 LLM으로 일반화
3. rules_library.json 생성
"""

import pandas as pd
import json
from collections import Counter, defaultdict
from typing import List, Dict, Tuple
from .solar_client import SolarClient


class RuleExtractor:
    """규칙 추출기 (Meta-Training)"""

    def __init__(self, solar_client: SolarClient):
        """
        Args:
            solar_client: Solar API 클라이언트
        """
        self.client = solar_client

    def extract_rules(
        self,
        train_csv_path: str,
        min_frequency: int = 2,
        verbose: bool = False
    ) -> Dict[str, List[Dict]]:
        """
        train.csv에서 규칙 추출

        Args:
            train_csv_path: train.csv 경로
            min_frequency: 최소 빈도 (기본 2)
            verbose: 상세 로그

        Returns:
            {
                "조사오류": [
                    {
                        "source_pattern": "친구에",
                        "target_pattern": "친구에게",
                        "frequency": 5,
                        "rule_desc": "사람/동물에 조사 '~에게' 사용"
                    },
                    ...
                ],
                "맞춤법": [...],
                ...
            }
        """
        if verbose:
            print(f"[1/4] train.csv 로드 중...")

        df = pd.read_csv(train_csv_path)

        if verbose:
            print(f"  - 총 {len(df)}행")

        # Step 1: (type, original, golden) 그룹핑
        if verbose:
            print(f"\n[2/4] 패턴 그룹핑 중...")

        patterns = defaultdict(Counter)  # {type: Counter((original, golden): count)}

        for _, row in df.iterrows():
            error_type = row.get('type', 'unknown')
            original = row.get('original_target_part', '').strip()
            golden = row.get('golden_target_part', '').strip()

            if not original or not golden or original == golden:
                continue

            patterns[error_type][(original, golden)] += 1

        if verbose:
            print(f"  - 오류 유형: {len(patterns)}개")
            for error_type, counter in sorted(patterns.items(), key=lambda x: sum(x[1].values()), reverse=True)[:5]:
                print(f"    • {error_type}: {sum(counter.values())}개 패턴")

        # Step 2: 빈도 필터링
        if verbose:
            print(f"\n[3/4] 빈도 필터링 (min={min_frequency})...")

        filtered_patterns = {}
        for error_type, counter in patterns.items():
            filtered = {k: v for k, v in counter.items() if v >= min_frequency}
            if filtered:
                filtered_patterns[error_type] = filtered

        total_patterns = sum(len(v) for v in filtered_patterns.values())
        if verbose:
            print(f"  - 필터링 후: {total_patterns}개 패턴")

        # Step 3: LLM으로 규칙 일반화
        if verbose:
            print(f"\n[4/4] LLM으로 규칙 일반화 중...")

        rules_library = {}

        for error_type, pattern_dict in filtered_patterns.items():
            if verbose:
                print(f"  - {error_type}: {len(pattern_dict)}개 패턴 처리 중...")

            rules = []

            # 빈도 높은 순으로 정렬 (상위 50개만)
            top_patterns = sorted(pattern_dict.items(), key=lambda x: x[1], reverse=True)[:50]

            # LLM 호출 (배치 처리)
            rule_desc = self._generalize_patterns(error_type, top_patterns, verbose)

            for (original, golden), freq in top_patterns:
                rules.append({
                    "source_pattern": original,
                    "target_pattern": golden,
                    "frequency": freq,
                    "rule_desc": rule_desc.get((original, golden), "")
                })

            rules_library[error_type] = rules

        if verbose:
            print(f"\n[완료] 총 {len(rules_library)}개 유형, {total_patterns}개 규칙 추출됨")

        return rules_library

    def _generalize_patterns(
        self,
        error_type: str,
        patterns: List[Tuple[Tuple[str, str], int]],
        verbose: bool
    ) -> Dict[Tuple[str, str], str]:
        """
        LLM으로 패턴 일반화

        Args:
            error_type: 오류 유형
            patterns: [((original, golden), frequency), ...]
            verbose: 상세 로그

        Returns:
            {(original, golden): rule_description, ...}
        """
        # 패턴이 너무 많으면 배치로 나눔
        batch_size = 20
        all_descriptions = {}

        for i in range(0, len(patterns), batch_size):
            batch = patterns[i:i+batch_size]

            # 프롬프트 생성
            prompt = f"""당신은 한국어 맞춤법 규칙 전문가입니다.

아래 오류 유형: **{error_type}**

다음 교정 패턴들을 분석하고, 각 패턴에 대해 간단한 규칙 설명을 작성하세요.

# 패턴 목록 (빈도순):
"""
            for idx, ((original, golden), freq) in enumerate(batch, 1):
                prompt += f"{idx}. \"{original}\" → \"{golden}\" (빈도: {freq})\n"

            prompt += """
# 출력 형식:
각 패턴마다 한 줄씩, 번호와 함께 간단한 규칙 설명 (15자 이내)

예:
1. 사람/동물에 조사 '~에게' 사용
2. 표준어 '금세' 사용
3. 숫자와 단위 띄어쓰기

출력:
"""

            messages = [{"role": "user", "content": prompt}]

            try:
                response = self.client.chat(messages, temperature=0.3, max_tokens=1024)

                # 응답 파싱
                for line in response.strip().split('\n'):
                    line = line.strip()
                    if not line:
                        continue

                    # "1. 규칙 설명" 형식 파싱
                    parts = line.split('.', 1)
                    if len(parts) == 2:
                        try:
                            idx = int(parts[0].strip())
                            desc = parts[1].strip()

                            if 1 <= idx <= len(batch):
                                (original, golden), freq = batch[idx-1]
                                all_descriptions[(original, golden)] = desc
                        except ValueError:
                            continue

            except Exception as e:
                if verbose:
                    print(f"    [경고] LLM 호출 실패: {e}")
                # 실패 시 기본 설명
                for (original, golden), freq in batch:
                    all_descriptions[(original, golden)] = f"{original} → {golden}"

        return all_descriptions

    def save_rules(self, rules_library: Dict, output_path: str):
        """
        규칙 라이브러리를 JSON으로 저장

        Args:
            rules_library: 규칙 딕셔너리
            output_path: 저장 경로
        """
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(rules_library, f, ensure_ascii=False, indent=2)

        print(f"[저장] {output_path}")