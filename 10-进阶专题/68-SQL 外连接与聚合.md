# SQL 外连接与聚合

> [学习目录](../README.md) · 专题 68

一张表记录书架，另一张表记录书籍。统计各书架中已上架的书籍数量，空书架也要保留。

```sql
WITH shelves(id) AS (VALUES (1), (2), (3)),
books(id, shelf_id, status) AS (
    VALUES (10, 1, 'ready'), (11, 1, 'ready'), (12, 2, 'pending')
)
SELECT s.id, COUNT(b.id) AS ready_count
FROM shelves AS s
LEFT JOIN books AS b
    ON b.shelf_id = s.id AND b.status = 'ready'
GROUP BY s.id
ORDER BY s.id;
```

| 书架 | 已上架数量 | 原因 |
|---|---:|---|
| 1 | 2 | 两条匹配记录 |
| 2 | 0 | 有书籍记录，但状态不符合 |
| 3 | 0 | 没有书籍记录 |

## 三个会改变结果的位置

1. 将状态过滤放在 `ON` 里，未匹配的左表行仍被保留。移到 `WHERE` 里时，未匹配行上的状态是 NULL，等值判断不能通过筛选。
2. `COUNT(b.id)` 只计非空编号。改用 `COUNT(*)` 会把外连接补出的行也计入。
3. `WHERE` 在聚合前筛选行，`HAVING` 在聚合后筛选组。例如在 `GROUP BY` 后加 `HAVING COUNT(b.id) = 0` 只保留书架 2 和 3。

## 相关基础

[20 UML、网络、操作系统与软件开发](../06-计算机基础/20-UML、网络、操作系统与软件开发.md)
