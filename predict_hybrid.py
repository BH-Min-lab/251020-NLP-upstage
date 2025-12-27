#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
predict_hybrid.py - 하이브리드 교정 시스템

Rule-based (빠르고 정확) + LLM (유연성) 결합

특징:
- 규칙 기반 전처리로 확실한 오류 교정
- LLM으로 남은 오류 교정
- API 호출 최소화 (케이스당 1회)

사용법:
    python predict_hybrid.py --test ../data/test.csv --rules rules_library.json --output submission_hybrid.csv
    python predict_hybrid.py --test ../data/test.csv --rules rules_library.json --output submission_hybrid.csv --verbose
"""

import argparse
import sys
import os
from pathlib import Path

import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv

# Windows 콘솔 UTF-8 설정
if sys.platform == 'win32':
    os.system('chcp 65001 > nul')
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

sys.path.insert(0, str(Path(__file__).parent))

from src import SolarClient, RuleManager, HybridCorrector, FewShotBuilder


def main():
    parser = argparse.ArgumentParser(
        description="하이브리드 교정 시스템 (Rule + LLM)"
    )
    parser.add_argument(
        "--test",
        default="../data/test.csv",
        help="교정할 테스트 CSV 경로"
    )
    parser.add_argument(
        "--rules",
        default="rules_library.json",
        help="규칙 라이브러리 JSON 경로"
    )
    parser.add_argument(
        "--output",
        default="submission_hybrid.csv",
        help="결과 저장 경로"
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
    parser.add_argument(
        "--train",
        default="../data/train.csv",
        help="Few-shot 예시용 train.csv 경로"
    )
    parser.add_argument(
        "--fewshot",
        type=int,
        default=20,
        help="Few-shot 예시 개수 (기본: 20)"
    )

    args = parser.parse_args()

    load_dotenv()

    # 경로 검증
    test_path = Path(args.test)
    rules_path = Path(args.rules)
    output_path = Path(args.output)

    if not test_path.exists():
        print(f"[오류] 테스트 파일을 찾을 수 없습니다: {test_path}")
        sys.exit(1)

    if not rules_path.exists():
        print(f"[오류] 규칙 파일을 찾을 수 없습니다: {rules_path}")
        print(f"  먼저 extract_rules.py를 실행하세요:")
        print(f"  python extract_rules.py --train ../data/train.csv --output rules_library.json")
        sys.exit(1)

    # 데이터 로드
    print(f"[1/5] 데이터 로드 중...")
    test_df = pd.read_csv(test_path)
    print(f"  - 테스트 데이터: {len(test_df)}행")

    if "err_sentence" not in test_df.columns:
        print(f"[오류] 'err_sentence' 열이 없습니다.")
        sys.exit(1)

    # 시스템 초기화
    print(f"\n[2/5] Solar Pro 2 클라이언트 초기화 중...")
    try:
        client = SolarClient(model=args.model)
        print(f"  - 모델: {args.model}")
    except ValueError as e:
        print(f"[오류] {e}")
        sys.exit(1)

    print(f"\n[3/5] 규칙 라이브러리 로드 중...")
    rule_manager = RuleManager(str(rules_path))

    # 규칙 통계 출력
    stats = rule_manager.get_stats()
    print(f"  - 오류 유형: {stats['total_types']}개")
    print(f"  - 총 규칙: {stats['total_rules']}개")
    print(f"  - 상위 유형:")
    for error_type, count in stats['top_types'][:5]:
        print(f"    - {error_type}: {count}개")

    # Few-shot 예시 생성
    print(f"\n[3.5/5] Few-shot 예시 생성 중...")
    train_path = Path(args.train)
    if not train_path.exists():
        print(f"  [경고] train.csv를 찾을 수 없습니다: {train_path}")
        print(f"  Few-shot 학습 없이 진행합니다.")
        fewshot_examples = None
    else:
        fewshot_builder = FewShotBuilder(str(train_path), max_examples=args.fewshot)
        fewshot_examples = fewshot_builder.build_fewshot_prompt(method='compact', n=args.fewshot)
        print(f"  - Few-shot 예시: {args.fewshot}개")
        print(f"  - 예시 길이: {len(fewshot_examples)}자")

    print(f"\n[4/5] 하이브리드 교정기 초기화 중...")
    corrector = HybridCorrector(
        solar_client=client,
        rule_manager=rule_manager,
        fewshot_examples=fewshot_examples
    )
    print(f"  [!] 하이브리드 방식 (Rule + LLM + Few-shot)")
    print(f"  - Step 1: 규칙 기반 전처리 (빠르고 정확)")
    print(f"  - Step 2: LLM 교정 with Few-shot (남은 오류)")
    if fewshot_examples:
        print(f"  - Few-shot: {args.fewshot}개 예시 사용")
    print(f"  - API 호출: 케이스당 1회 (총 {len(test_df)}회)")

    # 교정 수행
    print(f"\n[5/5] 하이브리드 교정 수행 중...")

    corrected_sentences = []

    for idx, row in tqdm(test_df.iterrows(), total=len(test_df), desc="교정 진행"):
        err_sentence = row['err_sentence']

        if args.verbose:
            print(f"\n{'='*80}")
            print(f"[{idx+1}/{len(test_df)}]")
            print(f"원문: {err_sentence[:100]}...")

        try:
            corrected = corrector.correct(err_sentence, verbose=args.verbose)
            corrected_sentences.append(corrected)

            if args.verbose and corrected != err_sentence:
                print(f"최종: {corrected[:100]}...")

        except Exception as e:
            print(f"\n[오류] {idx+1}번째 문장 교정 실패: {e}")
            corrected_sentences.append(err_sentence)

    # 결과 저장
    print(f"\n[완료] 결과 저장 중...")

    result_df = pd.DataFrame({
        'id': test_df['id'],
        'err_sentence': test_df['err_sentence'],
        'cor_sentence': corrected_sentences
    })

    result_df.to_csv(output_path, index=False, encoding='utf-8')
    print(f"  - 저장 완료: {output_path}")
    print(f"  - 총 {len(result_df)}행 교정됨")

    # 통계 출력
    num_changed = sum(
        orig != corr
        for orig, corr in zip(test_df['err_sentence'], corrected_sentences)
    )
    print(f"\n[통계]")
    print(f"  - 전체: {len(result_df)}행")
    print(f"  - 교정됨: {num_changed}행 ({num_changed/len(result_df)*100:.1f}%)")
    print(f"  - 원문 유지: {len(result_df)-num_changed}행 ({(len(result_df)-num_changed)/len(result_df)*100:.1f}%)")

    # 샘플 출력
    print(f"\n[샘플 교정 결과 (처음 5개 중 변경된 것)]")
    sample_count = 0
    for i in range(min(20, len(result_df))):
        err = test_df.iloc[i]['err_sentence']
        cor = corrected_sentences[i]
        if err != cor:
            sample_count += 1
            print(f"\n{sample_count}. 원문: {err[:80]}{'...' if len(err) > 80 else ''}")
            print(f"   교정: {cor[:80]}{'...' if len(cor) > 80 else ''}")
            if sample_count >= 5:
                break

    print(f"\n[비교] 이전 방식과 비교:")
    print(f"  - 기존 Diff:    교정 ~62% / Recall 31.91% / Precision 31.25%")
    print(f"  - 개선 Diff:    교정 ~47% / Recall 27.65% / Precision 39.39%")
    print(f"  - 하이브리드:  교정 {num_changed/len(result_df)*100:.1f}% / Recall ??? / Precision ???")
    print(f"\n  목표: Recall 45~55% / Precision 40~50%")
    print(f"  전략: 규칙 기반 전처리 + LLM 보완")

    print(f"\n[기대 효과]")
    print(f"  1. 규칙 기반으로 확실한 오류 교정 → Recall ↑")
    print(f"  2. LLM이 남은 오류만 처리 → API 호출 최소화")
    print(f"  3. 길이 검증으로 과교정 방지 → Precision 유지")

    # 제출 안내
    print(f"\n[제출]")
    print(f"  1. {output_path} 파일 확인")
    print(f"  2. id, err_sentence, cor_sentence 열 확인")
    print(f"  3. id, cor_sentence만 추출하여 제출 (필요시)")
    print(f"\n  예: result_df[['id', 'cor_sentence']].to_csv('submission.csv', index=False)")


if __name__ == "__main__":
    main()