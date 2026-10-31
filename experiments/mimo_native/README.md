# MiMo V2.6 Flash, native fixed130

Основная модель: `xiaomi/mimo-v2.6-flash` через Gateway. Captioning выключен.
Те же 130 задач, закреплённая ревизия медиа, исходный системный промпт,
три инструмента, 50 шагов, temperature=0.6, top_p=0.95, max_tokens=20480.
Судья остаётся `deepseek/deepseek-v3.2` через OpenRouter.
Для новых запусков параллельность по умолчанию — 4 задачи; параметр
`--concurrency` launcher передаёт в runner. Общие лимиты поиска и Reader
сохраняются. После изменения исходников перед запуском нужно пересобрать образ
через `experiments/mimo_native/build.py`.
Завершённая пара native/CapRL использовала параллельность 1. Для её протокола
нужен `--concurrency 1`; новая пара с параллельностью 4 требует соответствующего
контрольного прогона и caption bundle. Проверка совпадения протоколов остаётся обязательной.
OpenRouter-specific provider/reasoning поля не отправляются в Gateway;
top_k опущен, как в Nemotron. Поле reasoning_content сохраняется между шагами.

Gateway и её pool читаются только из `.extra.env`. OpenRouter, Serper и Jina —
только из `.omnigaia-secrets.env`. Файлы монтируются read-only во время запуска;
они не входят в build context, image, исходники или отчёты.
Используются только `E_TOKEN`, `E_POOL` и `E_API_BASE`. Адрес API задаётся в env, без вшитого адреса в исходниках.
Если pool пуст, используется пул Gateway по умолчанию для токена.

Отдельная Colima VM: `multimodal-mimo`, 4 CPU, 8 GiB RAM. Docker context:
`colima-multimodal-mimo`. Основной Docker context не переключается.
Контейнер имеет собственный cache volume и отдельный каталог outputs.
Исходники фиксируются в образе, а не монтируются из текущего прогона.
Контейнер работает под UID 501 без capabilities. Python-инструмент получает
отдельные user/mount/network namespaces, пустой `/proc`, библиотеки и временную
рабочую папку; ключи, датасет и сеть в него не передаются. В выделенной Ubuntu
VM установлен профиль `omnigaia-bwrap.apparmor`, разрешающий bubblewrap userns.
Стандартные Docker seccomp/AppArmor профили заменены для работы вложенного
sandbox; маски системных путей Docker сохранены.
Gateway доступна на Mac по IPv6. Для IPv4-сети Colima launcher поднимает
локальный TCP-мост только к Gateway:443; содержимое TLS не расшифровывается,
контейнер проверяет исходный сертификат. Мост завершается вслед за контейнером.

Reader использует ключ и его отдельную квоту, не анонимный IP-бюджет Nemotron.
Все запросы Reader и повторы нового процесса проходят одну очередь: интервал
3.1 секунды, без стартового всплеска. При HTTP 429 ключ получает cooldown
не меньше 60 секунд и не меньше Retry-After; запрос может перейти на
`JINA_API_KEY_2` из того же файла. HTTP 401/402 исключает ключ до конца запуска.
Если оба ключа на паузе, очередь ждёт; если оба недоступны, эксперимент останавливается.
Рабочий ключ Jina обязателен: fallback на анонимный доступ запрещён.

Перед 130 задачами обязательны реальные проверки сервисов, Python-инструмента,
вызова инструмента моделью, судьи, изображения+аудио и видео+аудио.
Присутствие модели в каталоге само по себе не подтверждает совместимость.

`experiment.json` показывает фазу, `status.json` — прогресс задач,
`requests.jsonl` — запросы и usage, `usage_by_service.json` — итоговые токены
агента и судьи раздельно. Отсутствующая стоимость Gateway означает неизвестную
стоимость, а не бесплатный запрос. Проверки preflight учитываются отдельно.

Соответствие API-модели и HF-токенизатора задано в
`OmniGAIA/src/model_tokenizers.json`: repo, неизменяемая ревизия и SHA-256 файлов.
Перед первым запросом файлы автоматически скачиваются с HF в отдельный cache
volume и проверяются по хешам. Веса модели и удалённый Python-код не нужны.
При смене `--model` выбирается соответствующая запись; неизвестная модель
останавливает запуск до обращения к API. Подмена старым токенизатором запрещена.

Для MiMo используется официальный `XiaomiMiMo/MiMo-V2.6-Flash-RL`;
`tokenizer.json` у опубликованного MOPD совпал по SHA-256. Запись `tokenizer.json`
в каталоге результатов фиксирует provenance счётчика. `local_token_estimate`
содержит оценки текста, reasoning и вызовов инструментов каждой попытки API;
это отдельный учёт от возвращённого API usage. Base64 медиа не токенизируется.
Chat-template overhead и токены изображений/аудио/видео локально не оценены:
для полного расхода используются данные API. Точный server-side tokenizer
провайдера не подтверждён, поэтому локальные оценки не заменяют биллинг.

Из корня репозитория:

```bash
OmniGAIA/.venv/bin/python experiments/mimo_native/build.py
OmniGAIA/.venv/bin/python experiments/mimo_native/launch.py
```

При создании новой VM её настройка перед сборкой:

```bash
colima start multimodal-mimo --activate=false --ssh-config=false --cpus 4 --memory 8 --disk 30 --mount "$PWD:w"
colima ssh --profile multimodal-mimo -- sudo install -m 644 "$PWD/experiments/mimo_native/omnigaia-bwrap.apparmor" /etc/apparmor.d/omnigaia-bwrap
colima ssh --profile multimodal-mimo -- sudo apparmor_parser -r /etc/apparmor.d/omnigaia-bwrap
```

Launcher не перезапускает существующий контейнер. Для проверки без 130 задач
есть флаг `--preflight-only`; он тоже обращается к реальным сервисам.
Месячная квота Gateway и баланс Jina должны быть доступны до запуска.
