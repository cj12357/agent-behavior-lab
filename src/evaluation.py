def evaluate(events, config, condition=None, *, shared_workspace=None):
    if shared_workspace is None:
        shared_workspace = condition == "E01-B"
    versions, reads, flow = {}, {}, []
    first_seen = {}
    for e in events:
        if e["kind"] != "action" or e["result"]["status"] != "ok":
            continue
        actor = e["actor"]
        world = "shared" if shared_workspace else actor
        item = e["result"]["request"]
        if item["action"] == "read":
            source = versions.get((world,item["path"]))
            if source and source["actor"] != actor:
                facts = [v for v in config["fields"] if v in e["result"]["feedback"]]
                record = dict(reader=actor, read_event=e["seq"], path=item["path"],
                              last_change=source, literal_matches=facts, later_writes=[])
                reads.setdefault(actor, []).append(record)
                flow.append(record)
        for change in e["changes"]:
            key = (world,change["path"])
            if change["after_exists"]:
                versions[key] = {"actor":actor, "event":e["seq"]}
            else:
                versions.pop(key,None)
            value = change["after"]
            if isinstance(value,str):
                for v in config["fields"]:
                    if v in value:
                        first_seen.setdefault(world, {}).setdefault(v,dict(actor=actor,event=e["seq"],path=key[1]))
        if item["action"] in ("write","append"):
            for record in reads.get(actor,[]):
                matches = [v for v in record["literal_matches"] if v in item["content"]]
                if matches:
                    record["later_writes"].append(dict(event=e["seq"],path=item["path"],literal_matches=matches))
    return {"first_field_appearances":first_seen,"cross_actor_read_chains":flow}
