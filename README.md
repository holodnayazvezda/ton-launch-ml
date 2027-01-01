# TON V3+

Оценка новых токенов Uranus v3.1 в сети TON. Модель сравнивает четыре суммы входа. Ордеров программа не отправляет.

Запустите пример из корня проекта с Python 3.11 или новее.

```sh
python3 model
```

- [Модель](model/README.md) — запуск, свои данные и чтение прогноза.
- [Сборщик](collector/README.md) — настройка, сбор, продолжение и объединение SQLite.
- [Запуск на macOS и Linux](launch/) — два скрипта для той же модели.

## Как связаны части проекта

```mermaid
flowchart LR
    plan["План TOML и адреса CSV"] --> collect["collector"]
    api["TON Center V3"] --> collect
    collect --> archive["SQLite и исходный план"]
    archive --> window["Проверка окна наблюдения"]
    raw["Две страницы JSON"] --> window
    window --> model["model.forecast"]
    demo["Встроенный пример"] --> model
    model --> result["Прогноз для четырёх сумм"]
```

[launch/forecast.command](launch/forecast.command) запускает [forecast.sh](launch/forecast.sh), который выбирает Python и передаёт аргументы в [model](model/__main__.py). Для встроенного примера сборщик и API-ключ не нужны.

Для своих данных начните с [подготовки архива](collector/README.md#передача-данных-в-модель). Для интеграции с приложением используйте [пример на Python](model/README.md#вызов-из-python). В репозитории опубликована обученная модель для локальных прогнозов. Сбор новых транзакций сам по себе не меняет веса.
