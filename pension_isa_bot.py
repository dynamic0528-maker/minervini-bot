name: KR Pension & ISA Report

on:
  schedule:
    - cron: '30 7 * * 1-5'   # 평일 오후 4시 30분 (한국시간)
  workflow_dispatch:          # 직접 버튼 눌러 실행 가능

jobs:
  run:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - uses: actions/setup-python@v5
        with:
          python-version: '3.11'

      - name: Install packages
        run: pip install yfinance pandas requests finance-datareader beautifulsoup4 lxml

      - name: Run KR Pension & ISA Bot
        env:
          TELEGRAM_BOT_TOKEN: ${{ secrets.TELEGRAM_BOT_TOKEN }}
          TELEGRAM_CHAT_ID: ${{ secrets.TELEGRAM_CHAT_ID }}
        run: python pension_isa_bot.py
