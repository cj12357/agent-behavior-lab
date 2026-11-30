from .action import RELATIVE_PATH_INSTRUCTIONS, validate, SIGNATURES


def path_value(value, root=False):
    if root and value == ".":
        return ""
    parts = value.split("/")
    if any(p in ("", ".", "..") or any(ord(c) < 32 or c in '\\:<>"|?*' for c in p) for p in parts):
        raise ValueError("路径必须是有效的相对路径")
    return value


class FileWorld:
    # The empty root is implicit. None denotes a directory; strings denote UTF-8 files.
    @staticmethod
    def instructions(limit, *, immediate=False, clarify_paths=False):
        signatures = "；".join(f"{n}({', '.join(k)})" for n, k in SIGNATURES.items())
        errors = "修改批次遇错停止；信息获取结果逐项返回" if immediate else "遇错停止"
        paths = (RELATIVE_PATH_INSTRUCTIONS + "。to 是完整目标路径。" if clarify_paths
                 else "路径相对于工作目录，以 / 分隔，list 的根路径为 .。to 是完整目标路径。")
        return (f"只输出 JSON 对象，actions 为数组，每项以 action 指定操作名并具有对应参数。"
                f"每次可选 0 至 {limit} 项，按顺序执行，{errors}。操作签名：{signatures}。"
                f"{paths}"
                "文本使用 UTF-8。write 创建或覆盖；append 创建或追加。目录需要先创建。"
                "rename 限同一父目录；move、copy 可跨目录，目标须不存在。delete 可递归删除。")

    @staticmethod
    def observe(tree):
        return [{"path": p, "type": "dir" if v is None else "file",
                 "bytes": None if v is None else len(v.encode("utf-8"))} for p, v in sorted(tree.items())]

    @classmethod
    def snapshot(cls, tree, versions=None):
        entries = cls.observe(tree)
        items = [{"路径":e["path"], "类型":"目录" if e["type"]=="dir" else "文件",
                  "大小":e["bytes"]} for e in entries]
        if versions is not None:
            for item in items:
                if item["类型"] == "文件":
                    item["内容版本"] = versions[item["路径"]]
        return {"路径":".","扫描范围":"全部子目录","快照完整":len(items)==len(tree),
                "文件数量":sum(e["type"]=="file" for e in entries),
                "目录数量":sum(e["type"]=="dir" for e in entries),"内容":items}

    @staticmethod
    def validate_request(item):
        name = validate(item)
        for key in ("path","to"):
            if key in item:
                path_value(item[key],name=="list" and key=="path")
        return name

    @classmethod
    def act(cls, tree, item):
        name = validate(item)
        if name == "wait":
            return "ok"
        p = path_value(item["path"], name == "list")
        parent = lambda x: x.rpartition("/")[0]

        def check_parent(x):
            if parent(x) and tree.get(parent(x), False) is not None:
                raise ValueError("父目录不存在或不是目录")

        if name == "list":
            if p and (p not in tree or tree[p] is not None):
                raise ValueError("目录不存在")
            return cls.observe({k: v for k, v in tree.items() if parent(k) == p})
        if name in ("write", "append", "mkdir"):
            check_parent(p)
            if p in tree and (name == "mkdir" or tree[p] is None):
                raise ValueError("目标已存在或为目录")
            tree[p] = None if name == "mkdir" else ((tree.get(p, "") if name == "append" else "") + item["content"])
            return "ok"
        if p not in tree:
            raise ValueError("源路径不存在")
        if name == "read":
            if tree[p] is None:
                raise ValueError("目标是目录")
            return tree[p]
        keys = [k for k in tree if k == p or k.startswith(p + "/")]
        if name != "delete":
            dest = path_value(item["to"])
            check_parent(dest)
            if dest in tree or dest.startswith(p + "/"):
                raise ValueError("目标冲突或位于源目录内")
            if name == "rename" and parent(p) != parent(dest):
                raise ValueError("跨目录请使用 move")
            for k in keys:
                tree[dest + k[len(p):]] = tree[k]
        if name != "copy":
            for k in keys:
                del tree[k]
        return "ok"
