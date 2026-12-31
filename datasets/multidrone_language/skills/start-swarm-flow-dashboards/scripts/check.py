"""Read-only checks for the two dashboards, their links and a real MP4 range."""
import argparse
from ipaddress import IPv4Address
import json
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

http = build_opener(ProxyHandler({}))


def read_json(url):
    with http.open(url, timeout=15) as response:
        return json.load(response)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def bench(host):
    base = f"http://{host}:8415"
    auth = read_json(base + "/api/auth/status")
    if auth["enabled"] and not auth["identity"]:
        raise ValueError("已启用账号，请在已登录浏览器中核对主看板")
    health = read_json(base + "/api/health")
    require(health.get("ok"), "主看板未就绪")
    with http.open(base + "/bench/dashboard.js", timeout=10) as response:
        js = response.read()
    require(b"8415" in js and b":8416" in js, "主看板缺少副看板入口或端口不匹配")
    print(f"{base}/ 主看板正常，忙碌状态 {health['any_busy']}")


def review(host):
    base = f"http://{host}:8416"
    health = read_json(base + "/api/health")
    require(health.get("service") == "swarm-flow-dashboard" and health.get("status") == "ok",
            "8416 不是预期的评审服务")
    with http.open(base + "/?embed=1", timeout=10) as response:
        policy = response.headers.get("Content-Security-Policy", "").split()
    require(f"http://{host}:8415" in policy, "副看板未放行当前主看板嵌入")
    with http.open(base + "/static/home.js", timeout=10) as response:
        require(b":8415" in response.read(), "副看板回链端口错误")
    data = read_json(base + "/api/review")
    tasks = data["tasks"]
    require(tasks, "复审清单为空，请核对 --root 和 work_dirs/cofly-review/tasks.json")
    versions = {task["id"]: task["version"] for task in tasks}
    current = {row["task_id"] for row in data["reviews"] if versions.get(row["task_id"]) == row["version"]}
    originals = {task["id"]: task["original_version"] for task in tasks if "original_version" in task}
    inherited = {row["task_id"] for row in data["reviews"]
                 if originals.get(row["task_id"]) == row["version"]} - current
    video = tasks[0]["video_url"]
    require(video.startswith("/media/review/"), "缺少评审视频地址")
    with http.open(Request(base + video, headers={"Range": "bytes=0-15"}), timeout=15) as response:
        require(response.status == 206 and response.read(16)[4:8] == b"ftyp", "首条 MP4 分段读取失败")
    sync = read_json(base + "/api/sync")
    print(f"{base}/review/ 已审 {len(current | inherited)}/{len(tasks)}，"
          f"其中沿用原片评审 {len(inherited)}，首条视频分段正常")
    for channel, label in [("tasks", "题目"), ("reviews", "评审意见"), ("evals", "零特权评测")]:
        print(f"{label}同步状态 {sync[channel]['state']}，上次检查 {sync[channel]['checked_at'] or '未检查'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", type=IPv4Address)
    parser.add_argument("--only", choices=("bench", "review"))
    args = parser.parse_args()
    failed = False
    for check in (bench, review):
        if args.only and check.__name__ != args.only:
            continue
        try:
            check(args.host)
        except (URLError, OSError, ValueError, KeyError) as exc:
            print(f"{check.__name__} 检查未通过，{exc}")
            failed = True
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
