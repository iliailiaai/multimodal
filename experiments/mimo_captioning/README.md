# MiMo native vs MiMo + CapRL, fixed130

Контроль: `OmniGAIA/outputs/mimo_native_fixed130`. Новый прогон:
`OmniGAIA/outputs/mimo_caprl_fixed130`, контейнер `omnigaia-mimo-caprl` в том же
Docker context `colima-multimodal-mimo`, отдельный cache volume.

Единственное изменение входов: отдельные изображения заменяются полными
описаниями CapRL. Видео и аудио остаются нативными. Модель MiMo, judge,
130 задач и их порядок, system prompt, инструменты, отсутствие active perception,
лимиты, sampling, media preprocessing и режим Jina совпадают с native baseline.
Перед основной очередью 19 полей протокола проверяются автоматически;
результат — `paired_protocol_validation.json`. Исходники фиксируются в Docker
образе и копируются в каталог результатов. Предыдущий контейнер не меняется.

`prepare.py` использует уже полученные EOS-complete описания CapRL MPS из
Nemotron-прогона на тех же изображениях, без редактирования, выбора по качеству
или повторной генерации. CapRL видел только изображение и фиксированный запрос
`Please describe this image in detail.`; вопрос и ответ задачи ему не передавались.
Файлы нового набора фиксируются хешами. При обработке каждой задачи проверяются
путь и SHA-256 реальных байтов изображения. Для всех попыток Gateway, включая
повторы и шаги с инструментами, изображения запрещены до отправки HTTP.

Счётчик привязан к официальным файлам MiMo `XiaomiMiMo/MiMo-V2.6-Flash-RL`
из реестра `model_tokenizers.json` с неизменяемой ревизией и SHA-256.
Изображение: Qwen2VLImageProcessor с опубликованным preprocessor_config,
число патчей / merge_size², затем токенизация расширенного image block с
vision delimiters. Счётчик по размерам проверяется настоящим preprocessing
на нескольких размерах, включая границы min/max pixels. Caption: токенизация
полного текстового блока, включая `[Image N description]` и закрывающий маркер.
Чистый текст описания также посчитан отдельно. Размеры исходных изображений
берутся из сохранённых CapRL-входов, соответствие байтов проверяется при запуске.

Это локальный контрфактуал, а не измеренный image usage API: точные resize и
правила биллинга провайдера не подтверждены. Видео/аудио в этот счётчик не входят.
`validation.json` содержит суммы при однократной подаче каждого вхождения;
`caption_metrics.json` — суммы на фактической caption-траектории со всеми
повторными отправками. Это не реконструкция траектории native baseline.
API usage агента и судьи и расходы preflight учитываются отдельно.

Запуск из корня проекта:

```bash
.venv-caption/bin/python experiments/mimo_captioning/prepare.py
OmniGAIA/.venv/bin/python experiments/mimo_native/build.py
OmniGAIA/.venv/bin/python experiments/mimo_native/launch.py \
  --caption-inputs OmniGAIA/data/mimo_caprl_fixed130
```

Перед полной очередью обязательный live preflight выполняет кодовый инструмент,
вызов инструмента моделью, judge, caption+audio и video+audio. Во время этого
preflight исходные изображения также не отправляются в MiMo.
