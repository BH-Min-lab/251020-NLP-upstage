#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Train 데이터로 교정 성능 테스트

목적:
1. 모델이 어떤 경우에 교정을 하지 않는지 확인
2. 교정했지만 틀린 경우 확인
3. 정답과 일치하는 경우는 제외하고 오류만 저장
"""

import sys
from pathlib import Path
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent))

from src import SolarClient, RuleManager, HybridCorrector


def main():
    load_dotenv()

    print("=" * 80)
    print("Train 데이터 교정 테스트")
    print("=" * 80)

    # 데이터 로드
    print(f"\n[1/4] 데이터 로드 중...")
    train_df = pd.read_csv("../data/train.csv")
    print(f"  - Train 데이터: {len(train_df)}행")

    # 시스템 초기화
    print(f"\n[2/4] 시스템 초기화 중...")
    client = SolarClient(model="solar-pro")
    rule_manager = RuleManager("rules_library.json")
    corrector = HybridCorrector(
        solar_client=client,
        rule_manager=rule_manager
    )
    print(f"  - 초기화 완료")

    # 교정 수행
    print(f"\n[3/4] Train 데이터 교정 중...")
    results = []

    for idx, row in tqdm(train_df.iterrows(), total=len(train_df), desc="교정 진행"):
        err_sentence = row['err_sentence']
        cor_sentence = row['cor_sentence']  # 정답

        try:
            # 교정 수행
            predicted = corrector.correct(err_sentence, verbose=False)

            # 결과 저장
            results.append({
                'index': idx,
                'type': row['type'] if 'type' in row else '',
                'err_sentence': err_sentence,
                'cor_sentence': cor_sentence,  # 정답
                'predicted': predicted,  # 모델 예측
                'is_correct': predicted == cor_sentence,  # 정답 일치 여부
                'is_changed': predicted != err_sentence,  # 교정 수행 여부
            })

        except Exception as e:
            print(f"\n[오류] {idx+1}번째 문장 교정 실패: {e}")
            results.append({
                'index': idx,
                'type': row['type'] if 'type' in row else '',
                'err_sentence': err_sentence,
                'cor_sentence': cor_sentence,
                'predicted': err_sentence,  # 오류 시 원문 그대로
                'is_correct': False,
                'is_changed': False,
            })

    # 결과 분석
    print(f"\n[4/4] 결과 분석 중...")
    result_df = pd.DataFrame(results)

    # 통계
    total = len(result_df)
    correct = result_df['is_correct'].sum()
    changed = result_df['is_changed'].sum()
    unchanged = total - changed

    print(f"\n[전체 통계]")
    print(f"  - 전체: {total}행")
    print(f"  - 정답 일치: {correct}행 ({correct/total*100:.1f}%)")
    print(f"  - 교정 수행: {changed}행 ({changed/total*100:.1f}%)")
    print(f"  - 원문 유지: {unchanged}행 ({unchanged/total*100:.1f}%)")

    # 오류 유형 분석
    print(f"\n[오류 유형별 분석]")

    # 1. 교정 안 함 (False Negative)
    not_changed_wrong = result_df[(~result_df['is_changed']) & (~result_df['is_correct'])]
    print(f"  1. 교정 안 함 (FN): {len(not_changed_wrong)}행")
    print(f"     → 교정해야 하는데 안 함 (Recall 하락 원인)")

    # 2. 교정했지만 틀림 (False Positive - 잘못된 교정)
    changed_wrong = result_df[result_df['is_changed'] & (~result_df['is_correct'])]
    print(f"  2. 교정했지만 틀림 (FP): {len(changed_wrong)}행")
    print(f"     → 교정했으나 정답과 다름 (Precision 하락 원인)")

    # 3. 교정하고 맞음 (True Positive)
    changed_correct = result_df[result_df['is_changed'] & result_df['is_correct']]
    print(f"  3. 교정하고 맞음 (TP): {len(changed_correct)}행")

    # 4. 교정 안 하고 맞음 (True Negative - 원문이 정답)
    not_changed_correct = result_df[(~result_df['is_changed']) & result_df['is_correct']]
    print(f"  4. 교정 안 하고 맞음 (TN): {len(not_changed_correct)}행")
    print(f"     → 원문이 이미 정답")

    # Recall/Precision 계산 (참고용)
    print(f"\n[성능 지표 계산]")
    tp = len(changed_correct)
    fp = len(changed_wrong)
    fn = len(not_changed_wrong)
    tn = len(not_changed_correct)

    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    print(f"  - TP (교정하고 맞음): {tp}")
    print(f"  - FP (잘못 교정): {fp}")
    print(f"  - FN (교정 안 함): {fn}")
    print(f"  - TN (원문이 정답): {tn}")
    print(f"  - Recall:    {recall*100:.2f}%")
    print(f"  - Precision: {precision*100:.2f}%")
    print(f"  - F1 Score:  {f1*100:.2f}%")

    # 모든 케이스 저장 (정답 일치 포함)
    print(f"\n[전체 결과 저장]")

    # 결과 유형 열 추가
    result_df['result_type'] = result_df.apply(
        lambda row: 'TP (교정하고 맞음)' if row['is_changed'] and row['is_correct']
                    else 'FP (잘못 교정)' if row['is_changed'] and not row['is_correct']
                    else 'FN (교정 안 함)' if not row['is_changed'] and not row['is_correct']
                    else 'TN (원문이 정답)',
        axis=1
    )

    # Recall과 Precision 점수 추가 (모든 행에 동일한 값)
    result_df['recall'] = f"{recall*100:.2f}%"
    result_df['precision'] = f"{precision*100:.2f}%"
    result_df['f1_score'] = f"{f1*100:.2f}%"

    # 저장할 열 선택
    save_df = result_df[[
        'index', 'type', 'result_type', 'err_sentence', 'cor_sentence', 'predicted',
        'is_correct', 'is_changed', 'recall', 'precision', 'f1_score'
    ]]

    # CSV 저장
    save_df.to_csv('train_test.csv', index=False, encoding='utf-8-sig')
    print(f"  - 저장 완료: train_test.csv")
    print(f"  - 전체 {len(save_df)}행 저장 (정답 일치 포함)")
    print(f"  - 열: index, type, result_type, err_sentence, cor_sentence, predicted,")
    print(f"        is_correct, is_changed, recall, precision, f1_score")

    # 샘플 출력
    print(f"\n[샘플 (각 유형별 2개씩)]")

    print(f"\n1. FN (교정 안 함) - 교정해야 하는데 안 함:")
    fn_samples = result_df[result_df['result_type'] == 'FN (교정 안 함)'].head(2)
    for idx, row in fn_samples.iterrows():
        print(f"\n   [Row {row['index']}] {row['type']}")
        print(f"   원문:   {row['err_sentence'][:80]}...")
        print(f"   정답:   {row['cor_sentence'][:80]}...")
        print(f"   예측:   {row['predicted'][:80]}...")

    print(f"\n2. FP (잘못 교정) - 교정했으나 정답과 다름:")
    fp_samples = result_df[result_df['result_type'] == 'FP (잘못 교정)'].head(2)
    for idx, row in fp_samples.iterrows():
        print(f"\n   [Row {row['index']}] {row['type']}")
        print(f"   원문:   {row['err_sentence'][:80]}...")
        print(f"   정답:   {row['cor_sentence'][:80]}...")
        print(f"   예측:   {row['predicted'][:80]}...")

    print(f"\n3. TP (교정하고 맞음) - 성공:")
    tp_samples = result_df[result_df['result_type'] == 'TP (교정하고 맞음)'].head(2)
    for idx, row in tp_samples.iterrows():
        print(f"\n   [Row {row['index']}] {row['type']}")
        print(f"   원문:   {row['err_sentence'][:80]}...")
        print(f"   정답:   {row['cor_sentence'][:80]}...")
        print(f"   예측:   {row['predicted'][:80]}...")

    print(f"\n완료! train_test.csv 파일을 확인하세요.")


if __name__ == "__main__":
    main()
