# Воспроизведение экспериментов

Команды выполняются из корня проекта. Расчёты проводятся локально.
Python 3.13.0, версии библиотек — в requirements.txt и results/environment.json.

Подготовка материалов статьи из сохранённых результатов:

    python code/prepare_project.py

Команда также воспроизводит отдельный пример данных и рисунок эксперимента на винах.
Для пересборки PDF статьи:

    python code/prepare_project.py --pdf

Нужны установленные pdfLaTeX и BibTeX. Готовые PDF включены в репозиторий.
Презентация пересобирается только при наличии локальной папки slide_sources/
и XeLaTeX. При отсутствии этой папки скрипт пропускает подготовку презентации.

    python -m pip install -r code/requirements.txt
    python code/prepare_paper.py

Команда prepare_paper.py восстанавливает рисунки, таблицы и статистические
сводки синтетических экспериментов по сохранённым результатам. Отдельные этапы:

    python code/experiment1.py
    python code/experiment2.py
    python code/experiment3.py
    python code/rate_approximation.py
    python code/summary_table.py

Скрипты читают results/main.csv и восстанавливают рисунки,
таблицы и сводки; обучение моделей при этом не запускается.

Создаются figures/experiment1.pdf и .png, results/experiment1_summary.csv,
results/experiment1_findings.json и paper/experiment1_table.tex.
Интервалы на рисунке — 95%-е интервалы Стьюдента для средних.
В таблице показаны средние и стандартные отклонения по повторениям.

rate_approximation.py строит figures/rate_approximation.pdf и .png,
сохраняет results/rate_fit.csv, rate_fit.json, rate_points.csv,
а также paper/rate_table.tex для приложения.
Для каждого a кривая c/sqrt(n) подбирается по всем четырём средним,
без свободного слагаемого. Интервал нормировки учитывает парность
объёмов внутри seed; отклонения кривой оцениваются отдельно.

experiment2.py восстанавливает figures/experiment2.pdf и .png,
paper/experiment2_table.tex, results/experiment2_summary.csv
и results/experiment2_findings.json. Используются различающие пары
при delta=0: шесть условий, четыре n, по 60 повторений.
Значения для исходной группы и точного правила не усредняются повторно
по n: это одни и те же численные ориентиры.

experiment3.py восстанавливает figures/experiment3.pdf и .png,
paper/experiment3_table.tex, results/experiment3_summary.csv,
experiment3_changes.csv и experiment3_findings.json.
Используются n=5400, шесть сочетаний a/rho и delta=0,2,4.
Интервалы относительного уменьшения: парный процентильный бутстрэп,
5000 перевыборок, зерно 20261117. Уменьшение вычисляется через отношение
средних; сравниваемые значения delta остаются связанными внутри seed.

summary_table.py строит paper/summary_table.tex и results/summary_table.json:
три целевые метки, четыре условия, по 60 повторений на ячейку.
В таблице объединены результаты трёх основных экспериментов.

## Полное повторение расчётов

    python code/study.py run --workers 4

Это длительный расчёт: 2160 обучений GMM, по 60 повторений для каждого
сочетания n, anchor и rho. Для каждой модели оцениваются три значения
силы внешнего признака; итог — 6480 строк.
Команда сохраняет результаты в results/main.csv и results/environment.json.
Для продолжения прерванного расчёта используется results/main_checkpoint.csv.
Перед независимым повторным расчётом сохраните копии результатов и уберите
checkpoint из папки results, если он остался от предыдущего запуска.

GMM имеет два компонента и полные ковариационные матрицы. Его вход —
семь признаков; истинная группа и внешний признак Z не используются
при обучении. Пара исключается интегрированием без переобучения GMM.
Генератор и расчёт вкладов находятся в study.py.

## Данные и повторения

results/main.csv содержит результаты основной вычислительной серии.
Ключ строки — anchor, rho, n, delta, seed;
набор условий имеет 60 повторений. V_G, V_C, V_star — вклады пары для
исходной группы, обученного GMM и правила с точными параметрами.

Идентификаторы повторений — 0–59; базовое зерно — 20261117.
Для разных n выборки вложенные; для сравниваемых условий используются
общие базовые случайные числа. Между повторениями обучающие выборки
независимы. Точки оценивания не используются при обучении.

data/example.csv — отдельный пример, исключённый из статистики.
Описание столбцов — в data/README.md.

## Сборка статьи

Из папки paper:

    pdflatex -interaction=nonstopmode -halt-on-error -no-shell-escape main.tex
    bibtex main
    pdflatex -interaction=nonstopmode -halt-on-error -no-shell-escape main.tex
    pdflatex -interaction=nonstopmode -halt-on-error -no-shell-escape main.tex
