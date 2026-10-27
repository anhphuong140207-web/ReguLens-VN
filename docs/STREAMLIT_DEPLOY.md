# Deploy ReguLens miễn phí trên Streamlit Community Cloud

## Chuẩn bị

Repository đã được push tại:

`https://github.com/anhphuong140207-web/ReguLens`

## Các bước deploy

1. Mở `https://share.streamlit.io/` và đăng nhập bằng GitHub.
2. Chọn **Create app**.
3. Chọn repository `anhphuong140207-web/ReguLens`.
4. Branch: `main`.
5. Main file: `app.py`.
6. Chọn Python 3.11 nếu giao diện cho phép.
7. Trong phần **Secrets**, nhập cấu hình provider.

## Secrets tối thiểu cho Kaggle

```toml
LLM_PROVIDER = "kaggle"
KAGGLE_MODEL = "google/gemini-3.1-flash-lite-preview"
KAGGLE_REQUEST_TIMEOUT_SECONDS = "30"
MODEL_PROXY_URL = "https://mp-staging.kaggle.net/models"
MODEL_PROXY_API_KEY = "..."
MODEL_PROXY_EXPIRY_TIME = "..."
```

Không commit các giá trị secret vào GitHub. Nếu Kaggle hết hạn hoặc không ổn định, có thể chuyển sang:

```toml
LLM_PROVIDER = "groq"
GROQ_API_KEY = "..."
GROQ_MODEL = "openai/gpt-oss-20b"
GROQ_MAX_OUTPUT_TOKENS = "1200"
```

## Lưu ý dữ liệu

Bản miễn phí phù hợp cho demo. Corpus đã approved nằm trong repository; file upload và review runtime không được xem là storage lâu dài. Muốn lưu dữ liệu người dùng bền vững, dùng Render persistent disk hoặc database.
