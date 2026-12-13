#!/usr/bin/env bash
set -euo pipefail

# پاک‌سازی فایل‌های باینری یا باینری‌های تست احتمالی
rm -f stress_test stress_xor check_xor xor_check heavy_suite clean_heavy dbg_xor \
      stress_model.bin xor_bias_test.bin heavy_suite_model.bin \
      run_stress_and_check.sh check_xor_convergence.sh run_xor_check.sh \
      run_heavy_suite.sh run_clean_heavy.sh

# بررسی وضعیت فعلی گیت و ریموت
git status -s
git remote -v

# اضافه کردن تمام تغییرات نهایی
git add -A

# اگر تغییری برای کامیت وجود داشت، کامیت و پوش کن
if ! git diff --cached --quiet; then
    git commit -m "feat(mlp): verify XOR & multi-layer convergence and comprehensive test suite"
    current_branch=$(git rev-parse --abbrev-ref HEAD)
    git push -u origin "$current_branch"
    echo "[OK] Changes committed and pushed to origin/$current_branch"
else
    echo "[INFO] No staged changes to commit."
fi
