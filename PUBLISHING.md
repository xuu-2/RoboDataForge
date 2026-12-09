# 上传 GitHub

当前源码工作版本为 v0.5.0 Alpha，新增[左右手分类](docs/hand-usage.md)。最初的 v0.4.0 Alpha 源码包保留不变。发布边界与已知问题见[发布说明](docs/release-notes-v0.4.0-alpha.md)。

## 首次上传

在 GitHub 新建空仓库 `robot-data-ops`，创建时先不要添加 README、LICENSE 或 .gitignore，避免与本地初始提交冲突。项目尚未指定 LICENSE，发布者可按项目需要另行选择。

在解压后的项目目录打开终端，执行：

```bash
git init -b main
git add .
git status --short
git diff --cached --stat
git commit -m "Initial public alpha release"
git remote add origin https://github.com/YOUR_NAME/robot-data-ops.git
git push -u origin main
```

把 `YOUR_NAME` 替换成 GitHub 用户名或组织名。推送时使用 Git 的浏览器登录或凭据管理器，不要将访问凭据写进仓库地址或配置示例。

如果 Git 提示缺少提交身份，仅为本仓库设置后重新执行 commit：

```bash
git config user.name "YOUR_NAME"
git config user.email "YOUR_GITHUB_EMAIL"
```

## 检查打包内容

源码包应包含 Python 源码、测试、示例配置、QC 页面及文档。原始 HDF5、录制视频、本地环境、访问 token、私有配置和运行结果已排除。之后新增文件时仍应在提交前查看 `git status --short`。

基础检查：

```bash
python -m pip install -r requirements.txt
python -m unittest -q test_robot_data_ops.py test_workflow.py test_time_alignment.py test_batch.py test_hand_usage.py
```

完整 LeRobot 导出仍需按[端到端说明](docs/end-to-end.md)配置运行环境。

## 已有仓库提交本次更新

```bash
git add .
git diff --cached --stat
git commit -m "Add hand usage classification operator"
git push
```
