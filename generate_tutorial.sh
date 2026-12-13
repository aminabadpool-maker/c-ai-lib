#!/usr/bin/env bash
set -euo pipefail

OUT_FILE="${1:-tutorial.txt}"

cat << 'TXT_EOF' > "$OUT_FILE"
================================================================================
                        راهنمای کار با کتابخانه c-ai-lib
        بهینه‌سازی MLP با float و TrainWorkspace در محیط C11 / Termux
================================================================================

۱. معرفی و وضعیت فعلی هسته
--------------------------------------------------------------------------------
کتابخانه c-ai-lib یک پیاده‌سازی سبک و کم‌سربار از شبکه عصبی چندلایه (MLP)
به زبان C11 است که برای اجرای سریع روی پردازنده‌های ARM و محیط Termux
بهینه‌سازی شده است.

در نسخه فعلی:
- حلقه‌های اصلی آموزش در mlp_train_step_ws (شامل Forward Pass، بروزرسانی
  بایاس و وزن‌ها، و تجمع گرادیان prev_d_out با dz_i) روی دقت float
  یکپارچه شده‌اند.
- ساختار TrainWorkspace بافرهای موقت لایه‌ها (z، a، out، d_a، d_z، d_out) را
  در طول آموزش نگه‌داری می‌کند تا تخصیص و آزادسازی مکرر حافظه کاهش یابد.
- بررسی متناهی بودن مقادیر با isfinite() در مسیرهای حساس حفظ شده است تا از
  پخش NaN یا Inf جلوگیری شود.
- پایداری لایه خروجی softmax و مومنتوم بالا (مانند 0.92) زیر بار تست‌های
  هدفمند سنجیده شده است.

۲. کامپایل استاندارد و سخت‌گیرانه
--------------------------------------------------------------------------------
    cc -std=c11 -O3 -Wall -Wextra -Werror -I. c_ai.c <source_file.c> -lm -o <out_bin>

۳. اجرای تست‌ها بدون فایل اضافی در مخزن
--------------------------------------------------------------------------------
    WORK_DIR="${TMPDIR:-$HOME}"

    cc -std=c11 -O3 -Wall -Wextra -Werror -I. c_ai.c tests/test_heavy_challenge.c -lm -o "$WORK_DIR/bin_heavy"
    "$WORK_DIR/bin_heavy"
    rm -f "$WORK_DIR/bin_heavy"

    if [ -f tests/test_weakness.c ]; then
        cc -std=c11 -O3 -Wall -Wextra -Werror -I. c_ai.c tests/test_weakness.c -lm -o "$WORK_DIR/bin_weakness"
        "$WORK_DIR/bin_weakness"
        rm -f "$WORK_DIR/bin_weakness"
    fi

۴. الگوی کلی استفاده از API
--------------------------------------------------------------------------------
    CaiStatus st = CAI_OK;
    MLP *mlp = mlp_create(3, &st);

    DenseLayer *l0 = dense_create(in_dim, h1, act_relu, false, &st);
    DenseLayer *l1 = dense_create(h1, h2, act_relu, false, &st);
    DenseLayer *l2 = dense_create(h2, out_dim, NULL, true, &st);

    mlp_set_layer(mlp, 0, l0);
    mlp_set_layer(mlp, 1, l1);
    mlp_set_layer(mlp, 2, l2);

    float final_loss = 0.0f;
    unsigned int seed = 456u;
    st = mlp_fit_momentum(mlp, inputs, targets, num_samples,
                          epochs, learning_rate, momentum,
                          true, &seed, &final_loss);

    Vector *out = mlp_forward(mlp, sample_input, &st);
    mlp_free(mlp);

۵. نکات نگهداری و گیت‌هاب
--------------------------------------------------------------------------------
- پیش از تغییر بزرگ در c_ai.c، پشتیبان را در ${TMPDIR:-$HOME} نگه‌دارید و پس
  از پایان کار فایل‌های موقت را پاک کنید.
- با git status -s و git diff --stat c_ai.c وضعیت مخزن را پیش از کامیت
  بررسی کنید.
TXT_EOF

echo "فایل $OUT_FILE با موفقیت ساخته شد."
