#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
extract_rules.py - 규칙 라이브러리 생성

train.csv의 original_target_part → golden_target_part에서 규칙 추출

사용법:
    python extract_rules.py --train ../data/train.csv --output rules_library.json
    python extract_rules.py --train ../data/train.csv --output rules_library.json --min-freq 3 --verbose
"""

import argparse
import sys
from pathlib import Path
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent))

from src import SolarClient, RuleExtractor


def main():
    parser = argparse.ArgumentParser(
        description="규칙 라이브러리 생성 (Meta-Training)"
    )
    parser.add_argument(
        "--train",
        default="../data/train.csv",
        help="train.csv 경로"
    )
    parser.add_argument(
        "--output",
        default="rules_library.json",
        help="규칙 라이브러리 저장 경로"
    )
    parser.add_argument(
        "--min-freq",
        type=int,
        default=2,
        help="최소 빈도 (기본: 2)"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="상세 로그 출력"
    )
    parser.add_argument(
        "--model",
        default="solar-pro",
        help="사용할 모델 (기본: solar-pro)"
    )

    args = parser.parse_args()

    load_dotenv()

    # 경로 검증
    train_path = Path(args.train)
    output_path = Path(args.output)

    if not train_path.exists():
        print(f"[오류] train.csv를 찾을 수 없습니다: {train_path}")
        sys.exit(1)

    # Solar 클라이언트 초기화
    print(f"[초기화] Solar Pro 2 클라이언트")
    try:
        client = SolarClient(model=args.model)
        print(f"  - 모델: {args.model}")
    except ValueError as e:
        print(f"[오류] {e}")
        sys.exit(1)

    # 규칙 추출기 초기화
    print(f"\n[초기화] 규칙 추출기")
    extractor = RuleExtractor(solar_client=client)

    # 규칙 추출
    print(f"\n{'='*80}")
    print(f"[규칙 추출 시작]")
    print(f"  - train.csv: {train_path}")
    print(f"  - 최소 빈도: {args.min_freq}")
    print(f"{'='*80}\n")

    rules_library = extractor.extract_rules(
        train_csv_path=str(train_path),
        min_frequency=args.min_freq,
        verbose=args.verbose
    )

    # 저장
    print(f"\n{'='*80}")
    print(f"[규칙 라이브러리 저장]")
    extractor.save_rules(rules_library, str(output_path))
    print(f"  - 파일: {output_path}")
    print(f"{'='*80}\n")

    # 통계 출력
    total_types = len(rules_library)
    total_rules = sum(len(rules) for rules in rules_library.values())

    print(f"[통계]")
    print(f"  - 오류 유형: {total_types}개")
    print(f"  - 총 규칙: {total_rules}개")

    print(f"\n[오류 유형별 규칙 개수 (상위 10개)]")
    type_counts = [(t, len(rules)) for t, rules in rules_library.items()]
    type_counts.sort(key=lambda x: x[1], reverse=True)

    for idx, (error_type, count) in enumerate(type_counts[:10], 1):
        print(f"  {idx:2d}. {error_type:20s}: {count:3d}개")

    print(f"\n[빈도 높은 규칙 (상위 20개)]")
    all_patterns = []
    for error_type, rules in rules_library.items():
        for rule in rules:
            all_patterns.append((
                error_type,
                rule['source_pattern'],
                rule['target_pattern'],
                rule['frequency']
            ))

    all_patterns.sort(key=lambda x: x[3], reverse=True)

    for idx, (error_type, source, target, freq) in enumerate(all_patterns[:20], 1):
        print(f"  {idx:2d}. [{error_type:12s}] \"{source}\" → \"{target}\" (빈도: {freq})")

    print(f"\n[다음 단계]")
    print(f"  1. rules_library.json 확인")
    print(f"  2. predict_hybrid.py 실행:")
    print(f"     python predict_hybrid.py --test ../data/test.csv --rules {output_path}")


if __name__ == "__main__":
    main()