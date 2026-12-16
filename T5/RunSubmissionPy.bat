@echo off
rem Stage a clean source tree (no README.md, tools/, out/, or .vs/) so the grader scan sees only CMakeLists.txt, include/, src/, third_party/.
if exist _pkg rmdir /s /q _pkg
mkdir _pkg
copy CMakeLists.txt _pkg\ >nul
xcopy /e /i /q include _pkg\include >nul
xcopy /e /i /q src _pkg\src >nul
xcopy /e /i /q third_party _pkg\third_party >nul
python tools\submit.py --team "Team-8" --members "Jasmine Soh, Colin Rocks, Julian Soh" --category fp16 --batch 128 --tier 5 --src _pkg --engine-args "--conv tensor --refine-tau 0.02" --outdir submissions
python tools\submit.py --team "Team-8" --members "Jasmine Soh, Colin Rocks, Julian Soh" --category fp32 --batch 128 --tier 5 --src _pkg --engine-args "--conv igemm-reg" --outdir submissions
rmdir /s /q _pkg
