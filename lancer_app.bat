@echo off
title Gold Prospect - Lancement
cd /d "%~dp0"

echo ========================================
echo   Gold Prospect - Recherche de Python
echo ========================================
echo.

REM --- Chercher Python dans les emplacements courants ---
set PYTHON=

for %%V in (313 312 311 310 39 38) do (
    if exist "C:\Users\%USERNAME%\AppData\Local\Programs\Python\Python%%V\python.exe" (
        set PYTHON=C:\Users\%USERNAME%\AppData\Local\Programs\Python\Python%%V\python.exe
        set SCRIPTS=C:\Users\%USERNAME%\AppData\Local\Programs\Python\Python%%V\Scripts
        goto :found
    )
)
for %%V in (313 312 311 310 39 38) do (
    if exist "C:\Program Files\Python%%V\python.exe" (
        set PYTHON=C:\Program Files\Python%%V\python.exe
        set SCRIPTS=C:\Program Files\Python%%V\Scripts
        goto :found
    )
)
REM Essai via where
for /f "delims=" %%i in ('where python 2^>nul') do (
    set PYTHON=%%i
    goto :found
)

echo ERREUR : Python introuvable sur cet ordinateur.
echo Telechargez-le sur https://www.python.org/downloads/
echo.
pause
exit /b 1

:found
echo Python trouve : %PYTHON%
"%PYTHON%" --version
echo.

echo Installation des dependances...
"%PYTHON%" -m pip install streamlit numpy scipy scikit-image matplotlib pandas Pillow --quiet
echo.

echo Lancement de l'application...
echo Le navigateur va s'ouvrir automatiquement.
echo Pour arreter l'application : fermez cette fenetre.
echo.
"%PYTHON%" -m streamlit run app.py

pause
