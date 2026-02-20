{
  echo "## python"
  python -V
  python -c "import sys; print(sys.executable)"
  echo
  echo "## pip"
  pip -V
  echo
  echo "## editable"
  pip list --editable
  echo
  echo "## key versions"
  python -c "import numpy, pandas, scipy, streamlit, plotly; \
print('numpy', numpy.__version__); \
print('pandas', pandas.__version__); \
print('scipy', scipy.__version__); \
print('streamlit', streamlit.__version__); \
print('plotly', plotly.__version__)"
  echo
  echo "## freeze"
  pip freeze
} > env_report.txt
