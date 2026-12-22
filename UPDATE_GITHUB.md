# Обновление ранее опубликованного проекта (Windows PowerShell)

Архив содержит исправленные исходники, учебные данные, инструкции и
результаты контрольного запуска. В нём нет каталога .git: история коммитов
остаётся в вашем опубликованном репозитории. Не используйте git init в новой
распакованной папке и не заменяйте существующий .git.

## 1. Распакуйте архив
Распакуйте ZIP через Проводник. Внутри находится папка neural_network_practice.

## 2. Замените исходники в существующем рабочем каталоге Git
Откройте прежний каталог проекта, где ранее выполняли git push. Проверьте:
```powershell
git status
git remote -v
git log --oneline -4
```
В origin должен быть https://github.com/7000GhoSt0007/neural_network_practice.git.
Если в каталоге есть ваши незакоммиченные правки, сначала сохраните их
отдельно. Скопируйте содержимое распакованной папки (в том числе скрытые
файлы .gitignore и .env.example) поверх прежних исходников с заменой файлов.
Не удаляйте .git и .venv. Не копируйте старые результаты в data/output.

Если прежняя папка потеряна, сначала создайте рабочую копию:
```powershell
cd $HOME\Desktop
git clone https://github.com/7000GhoSt0007/neural_network_practice.git neural_network_practice_update
cd neural_network_practice_update
```
После этого скопируйте содержимое распакованной папки в эту новую рабочую
копию, затем выполните следующие шаги в ней.

## 3. Проверьте проект
Если .venv не создана, выполните:
```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
Откройте PowerShell из корня проекта и выполните:
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
Ожидается 8 успешно пройденных тестов и OK.
Сделайте скриншот личного запуска для отчёта, если преподаватель требует
подтверждение именно окончательной версии.

## 4. Создайте новый коммит
```powershell
git status
git add part1_mlp part2_prepare part3_parallel tests README.md UPDATE_GITHUB.md checks requirements.txt .gitignore .env.example data/input
git diff --cached --stat
git commit -m "Fix CSV validation and strengthen tests"
git push origin main
git log --oneline -5
```
Если GitHub попросит авторизацию, завершите её в браузере.
После успешной отправки обновите страницу репозитория и проверьте, что
новый коммит отображается. Старые коммиты по трём частям должны остаться.

## 5. Повторите демонстрационные команды (при необходимости)
См. README.md в каждой части. Для Windows вместо python можно использовать
.\.venv\Scripts\python.exe. Замеры времени будут отличаться от контрольной
среды — это нормально. Данные и тестовые прогнозы при тех же настройках
должны совпадать с точностью вычислений.
