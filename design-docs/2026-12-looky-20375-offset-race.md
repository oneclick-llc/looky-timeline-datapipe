---
status: IMPLEMENTED
---

# Безопасный offset при отложенном commit

## Context

`BatchTransformStep` вычисляет offset входной таблицы после обработки батча по
максимальному `update_ts` обработанных ключей. Писатель датирует строки в начале
`store_chunk`, а commit выполняет позже. Поэтому offset может перескочить через
строку, которая была создана до батча, но стала видна после его завершения.

## Goal

Done when:

- строка с более старым `update_ts`, закоммиченная после обработки батча,
  попадает в следующий прогон шага;
- уже обработанные строки не переобрабатываются из-за защитного окна;
- regression-тест воспроизводит порядок событий из production.

Non-goals:

- изменение схемы мета-таблиц;
- исправление отдельных шагов `looky-timeline`;
- побатчевый commit offset.

## Approach

Фиксировать `update_ts` результата непосредственно перед `store_chunk`, а не
в момент старта трансформации. Это убирает искусственно устаревшие timestamps
после долгого чтения или вычисления. Дополнительно при чтении использовать окно:
искать изменения начиная с offset минус 15 минут. Оно остаётся защитой от
реального commit race, а финальный фильтр по `process_ts` не допускает повторной
обработки уже успешных строк.

## Implementation Steps

1. Добавить regression-тест с поздним commit старого `update_ts`.
2. Фиксировать timestamp результата на границе записи.
3. Добавить защитное окно к фильтрам чтения offset.
4. Проверить тесты offset-оптимизации и обновить pin в `looky-timeline`.

## Verification

- `TEST_DB_ENV=sqlite uv run --package datapipe-core pytest -q tests/test_offset_race.py` — `1 passed`.
- `TEST_DB_ENV=sqlite uv run --package datapipe-core pytest -q tests/test_offset*.py tests/offset_edge_cases --ignore=tests/offset_edge_cases/test_offset_production_bug.py` — `47 passed, 2 skipped, 1 xfailed, 1 xpassed`.
- `uv lock --check` в `looky-timeline/app` — успешно.
