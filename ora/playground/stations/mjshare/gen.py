"""Generate mjshare.c's pointer list from this MuJoCo's mjmodel.h (every array pointer after `buffer`)."""
import re, sys
h = open(sys.argv[1]).read()
body = h[h.index("void*     buffer;"):h.index("} mjModel;")]
names = re.findall(r"^\s*\w+\*\s+(\w+);", body, re.M)
assert names[0] == "buffer", names[:3]
src = open(sys.argv[2]).read().replace("/*@POINTERS@*/", " \\\n".join(f"  X({n})" for n in names[1:]))
open(sys.argv[3], "w").write(src)
print(len(names) - 1, "array pointers")
