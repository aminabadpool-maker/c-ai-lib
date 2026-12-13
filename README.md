# c-ai-lib

کتابخانه سبک، ایمن از نظر حافظه و پایدار از نظر عددی به زبان **C** برای عملیات برداری/ماتریسی، توابع فعال‌سازی، شبکه‌های چندلایه (MLP) و آموزش با پس‌انتشار خطا (Backpropagation + SGD).

## ساختار پروژه

- c_ai.h: تعریف ساختارهای Vector، Matrix، DenseLayer، MLP، کدهای وضعیت CaiStatus و اعلان توابع.
- c_ai.c: پیاده‌سازی مدیریت ایمن حافظه، ضرب ماتریس و بردار، توابع فعال‌سازی و مشتق‌ها، Softmax پایدار، عبور رو به جلو و پس‌انتشار خطا با MSE و SGD.
- main.c: تست‌های اعتبارسنجی، مقادیر مرزی، همگرایی آموزش و تست‌های استرس.

## کامپایل و اجرا

gcc -Wall -Wextra -Werror -O2 main.c c_ai.c -o c_ai_test -lm && ./c_ai_test && rm -f c_ai_test

## ارسال به GitHub

git add . && git commit -m "Add backpropagation and README" && git push
