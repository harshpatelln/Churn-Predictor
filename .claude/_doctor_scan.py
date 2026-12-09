import os, json, glob, collections, datetime

home = os.environ.get('HOME')
root = os.path.join(home, '.claude', 'projects')

# Collect all transcript files
all_files = []
for proj in glob.glob(os.path.join(root, '*')):
    for f in glob.glob(os.path.join(proj, '**', '*.jsonl'), recursive=True):
        all_files.append(f)

print(f"Total transcript files: {len(all_files)}")

# Scan for denials + tool usage
denial_tools = collections.Counter()
denial_kinds = collections.Counter()
tool_use_counts = collections.Counter()
skill_invocations = collections.Counter()
mcp_tool_calls = collections.Counter()
slash_invocations = collections.Counter()
hook_durations = collections.defaultdict(list)
hook_events = collections.Counter()
hook_timeouts = collections.Counter()
start = None
end = None
m, n = 0, 0

for f in all_files:
    try:
        mt = os.path.getmtime(f)
        ts = datetime.datetime.fromtimestamp(mt)
        if start is None or ts < start:
            start = ts
        if end is None or ts > end:
            end = ts
    except OSError:
        pass
    try:
        with open(f, 'r', encoding='utf-8', errors='replace') as fh:
            lines = []
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                lines.append(obj)
    except Exception as e:
        continue

    # Build map from assistant tool_use entries -> id->name and uuid->name
    uuid_to_tool = {}
    for obj in lines:
        if obj.get('type') == 'assistant':
            msg = obj.get('message') or {}
            uuid = obj.get('uuid')
            for c in msg.get('content') or []:
                if c.get('type') == 'tool_use':
                    tu_id = c.get('id')
                    name = c.get('name')
                    if tu_id and name:
                        uuid_to_tool[tu_id] = name
                        tool_use_counts[name] += 1
                        if name == 'Skill':
                            skill_invocations[c.get('input', {}).get('skill', '?')] += 1
                        if name.startswith('mcp__'):
                            mcp_tool_calls[name] += 1
                    if uuid and name:
                        uuid_to_tool[uuid] = name

    # Scan user denial entries
    for obj in lines:
        if obj.get('type') == 'user' and obj.get('toolDenialKind'):
            kind = obj.get('toolDenialKind')
            denial_kinds[kind] += 1
            tool_name = None
            # check toolUseResult
            tur = obj.get('toolUseResult') or {}
            if isinstance(tur, dict):
                tu_id = tur.get('toolUseId') or tur.get('id')
                tool_name = uuid_to_tool.get(tu_id)
            # check message content
            msg = obj.get('message') or {}
            content = msg.get('content') or []
            for c in content:
                if c.get('type') == 'tool_use':
                    tool_name = c.get('name')
                    break
            if tool_name:
                denial_tools[tool_name] += 1
            else:
                denial_tools['UNKNOWN'] += 1

print("\n=== TOOL USAGE (assistant tool_use entries) ===")
for name, c in tool_use_counts.most_common(25):
    print(f"  {name}: {c}")
print("\n=== SKILL INVOCATIONS ===")
if skill_invocations:
    for s, c in skill_invocations.most_common():
        print(f"  {s}: {c}")
else:
    print("  (none)")
print("\n=== MCP TOOL CALLS ===")
if mcp_tool_calls:
    for s, c in mcp_tool_calls.most_common():
        print(f"  {s}: {c}")
else:
    print("  (none)")
print("\n=== DENIALS ===")
print(f"Total denial entries: {sum(denial_kinds.values())}")
print(f"Kinds: {dict(denial_kinds)}")
print(f"Tools denied:")
for t, c in denial_tools.most_common(20):
    print(f"  {t}: {c}")
print(f"\nWindow: {start} -> {end}")
