-- 初始化Postgres数据库 (在Postgres容器启动时自动执行)
-- mlflow库由POSTGRES_DB=mlflow创建，这里只创建额外的库
CREATE DATABASE airflow OWNER admin;
CREATE DATABASE langfuse OWNER admin;
