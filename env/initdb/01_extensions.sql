-- Инициализация кластера PostGIS для учебного стенда.
-- Выполняется ОДНОКРАТНО при создании пустого тома postgis-data.
-- После изменения файла нужен `docker compose down -v` (данные БД будут потеряны).

CREATE EXTENSION IF NOT EXISTS postgis;

CREATE SCHEMA IF NOT EXISTS bronze AUTHORIZATION geo;
CREATE SCHEMA IF NOT EXISTS silver AUTHORIZATION geo;
CREATE SCHEMA IF NOT EXISTS gold   AUTHORIZATION geo;

COMMENT ON SCHEMA bronze IS 'Сырые данные «как пришли» из источника';
COMMENT ON SCHEMA silver IS 'Очищенные, валидированные, приведённые к CRS слои';
COMMENT ON SCHEMA gold   IS 'Витрины: агрегаты по зонам/H3, готовые к анализу и публикации';

GRANT ALL ON SCHEMA bronze, silver, gold TO geo;
