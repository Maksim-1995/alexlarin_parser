# Шаблон Agent Evaluation Harness

Система оценки работы AI-агентов с двумя уровнями.

## Уровень A — Offline Evaluation (без LLM)

Проверяет:
- корректность регистрации агентов;
- наличие обязательных ролей (permissions);
- ограничения прав (review-агенты не имеют edit allow);
- доступность Skills;
- структуру конфигурации;
- соответствие разрешений требованиям;
- корректность файлов Harness.

Запуск:
```bash
python tools/agent_evaluation.py
```

Результат: PASS/FAIL + автоматически вычисляемые метрики (число агентов, число навыков, пройденные проверки).

## Уровень B — Runtime Evaluation (требует LLM)

После восстановления доступа к моделям проверяет:
- способность architect формировать технический план;
- способность build реализовывать задачу;
- способность tester выявлять ошибки;
- способность reviewer обнаруживать дефекты;
- способность security выявлять риски;
- качество итоговой агрегации.

Метрики (заполняются после запуска с реальными моделями):
- Task Success Rate
- Test Pass Rate
- Review Findings
- Security Violations
- Regression Count
- Token Usage
- Latency
- Cost (если провайдер предоставляет данные)

**Не подставляйте вымышленные значения.** Недоступные метрики помечайте как `N/A`.

Отличайте автоматически вычисляемые метрики от экспертных оценок.

## Сценарии

Шаблон сценариев содержит 6 сценариев (architect_planning, build_implementation, tester_error_detection, reviewer_defect_detection, security_risk_detection, aggregation_quality), каждый со статусом `PENDING_RUNTIME_VALIDATION` до проведенияruntime-этапа.