# 版本归档与更新记录

2026-11-18：按用户要求补录中间产品。入口：[GitHub Releases](https://github.com/0frost0/research-assistant-zotero/releases)。全部新增版本标记为 prerelease；归档日期不冒充历史发布日期。

- 历史 `v0.1.0`、`v0.2.0` 保留公开 XPI 与校验和。`v0.3.0`–`v0.3.10` 标签提供清理后的插件源码和归档说明，同期后端快照缺失。
- 2026-11-22：`v0.3.0`–`v0.3.13` 含内部 SSH 示例的 XPI 已撤下，原字节保存在本地。需要安装或升级请使用 [v0.3.14](https://github.com/0frost0/research-assistant-zotero/releases/tag/v0.3.14)。仓库历史重写后，旧收据中的 commit 和校验和用于核对当时的产物。
- 原 `research` release 保留。它的 0.2.0 包与本地同版本包不同，`v0.2.0` 同时保留原发布包及命名为 `local-retained` 的变体，不覆盖历史。
- `v0.3.15` 的工作台在当前 Zotero 实例打开 PDF 引文。同版本后端支持文本问答按原句编号补正；此项需要更新后端源码。原生点击验收的命令见[有据问答交付说明](../有据问答交付.md#从工作台复验-pdf-引文)。
- `v0.3.11`：本次完整源码与后端修复、插件包、回归记录和实验统计。源码发布不自动部署服务；只更新 XPI 不会安装 Python 后端、模型或数据库。
- 补充资产 `public-experiment-receipts.zip` 提供公开数据实验统计、指纹及合成记忆检索结果。可读副本位于 [artifacts](artifacts/)。
- 归档工具：`scripts/archive_github_releases.py`。`prepare` 校验包 manifest、哈希和差异；`publish` 使用系统 Git 凭据，不写出密钥，不覆盖已有 release 资产。

| 版本 | 包内变更／阶段内容 |
| --- | --- |
| 0.1.0 | 初始 bridge、bootstrap、manifest |
| 0.2.0 | 分类工作台、文献与笔记同步；两份留存变体 |
| 0.3.0 | 个人记忆、问答历史、反馈、版本引用、本机设置的累积版本 |
| 0.3.1 | 递增版本区分旧设置窗口；留存包除 manifest 外与0.3.0相同 |
| 0.3.2 | Windows PathUtils 路径拼接 |
| 0.3.3 | SSH 可执行文件配置与 Windows 查找 |
| 0.3.4 | 曾加入 MinerU disabled，下一版撤回；保留失败设计 |
| 0.3.5 | 索引准备状态；恢复 MinerU local/remote |
| 0.3.6 | MinerU 转发、候选与入选计数、检索／纠正轨迹 |
| 0.3.7 | Zotero 10 分类接口、个人记忆轨迹、地址规范化提示 |
| 0.3.8 | Reranker 转发、算法与降级状态 |
| 0.3.9 | 实验图文问答、受控图片和视觉来源标签 |
| 0.3.10 | 实验充分性开关、检查轨迹与图片计费说明 |
| 0.3.11 | 后端严格决策类型、实验收据 CI、历史归档；插件逻辑未变 |
| 0.3.12 | 文本资产LF归一化，修复Git autocrlf导致的跨平台构建差异 |
| 0.3.13 | 历史回答回显已保存评分，取消问答后清除进度提示；Zotero 10.0.8 实测取消、重试和反馈回看 |
| 0.3.14 | 引导使用本机 SSH 配置中的别名，更新清单指向新包及其校验值 |

这些说明由真实包逐文件比对及历史故障笔记整理；同期后端改动不冒充 XPI 内的内容。实验负结果保留在 [公开资源调研](../充分性公开资源调研.md)、[QASPER](../QASPER微调记录.md)、[SetR](../SetR重跑记录.md)、[IC6](../IC6提升调研.md)、[RINSE](../RINSE第三阶段.md)。公开附件为汇总和指纹，私人原文、数据库、凭据与未授权模型权重不发布。



0.3.11 的同工作区双构建一致，干净 Git 源码构建得到不同哈希。0.3.12 统一了换行处理。

发布完成：15个新增prerelease；原research保留。前14版31资产实际下载核验通过；0.3.12干净源码构建、GitHub资产digest、更新清单及main/tag CI通过，后续再次下载遇到网络超时。详见 [历史资产收据](artifacts/releases-archive-verification.json) 与 [0.3.12收据](artifacts/release-0312-verification.json)。
