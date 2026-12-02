# Project report

- `ReguLens_VN_AI_Project_Report.tex`: source LaTeX.
- `ReguLens_VN_AI_Project_Report.pdf`: bản PDF hiện có.

Báo cáo dùng XeLaTeX và font Unicode:

```powershell
xelatex -interaction=nonstopmode -output-directory report report\ReguLens_VN_AI_Project_Report.tex
xelatex -interaction=nonstopmode -output-directory report report\ReguLens_VN_AI_Project_Report.tex
```

Nếu chưa có XeLaTeX, cài TeX Live hoặc MiKTeX trước khi build PDF.
