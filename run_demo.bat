@echo off
echo ============================================
echo   ML Platform - Demo Data Setup
echo ============================================
echo.

echo Step 1: Generating demo data...
python scripts\generate_demo_data.py

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo Error generating demo data!
    pause
    exit /b 1
)

echo.
echo ============================================
echo   Demo data generated successfully!
echo ============================================
echo.
echo Starting Streamlit dashboard...
echo.
streamlit run app.py

pause
