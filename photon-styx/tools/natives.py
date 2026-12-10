#!/usr/bin/env python3
"""The native adapter's table tools (route N, 9-native-line.md section 0).

  natives.py declare <jar>... > src/adapter/natives.list
      Every native method the jars declare in the adapted classes (OpenCV, WPILib AprilTag), one
      per line: "<class> <name> <descriptor>". build.rs generates an export for each: the
      implementation named in src/adapter/natives.table, or a stub that throws
      UnsupportedOperationException naming the function. An OpenCV bump is: rerun this, rebuild.

  natives.py check --classes <dir|jar>... --libs <jar>... --list natives.list --table natives.table
                   --pending pending.list
      The build check. Resolves, from PhotonVision's bytecode, every adapted native it can reach
      (through the libraries' own Java, superclasses and finalizers included) and fails on any
      that is neither implemented (natives.table) nor listed as pending for a later step
      (pending.list), or on a table or pending entry that is not a declared native.
"""
import os
import struct
import sys
import zipfile

ADAPTED = ("org/opencv/", "org/wpilib/vision/apriltag/jni/AprilTagJNI")
ACC_NATIVE = 0x0100

# Bytecode operand lengths after the opcode (tableswitch, lookupswitch and wide are special).
OPLEN = {}
for op in range(256):
    OPLEN[op] = 0
for op in (0x10, 0x12, 0x15, 0x16, 0x17, 0x18, 0x19, 0x36, 0x37, 0x38, 0x39, 0x3A, 0xA9, 0xBC):
    OPLEN[op] = 1
for op in (0x11, 0x13, 0x14, 0x84, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xBB, 0xBD, 0xC0,
           0xC1, 0xC6, 0xC7, 0xA7, 0xA8) + tuple(range(0x99, 0xA7)):
    OPLEN[op] = 2
OPLEN[0xC5] = 3
for op in (0xB9, 0xBA, 0xC8, 0xC9):
    OPLEN[op] = 4
INVOKES = (0xB6, 0xB7, 0xB8, 0xB9)


class ClassFile:
    def __init__(self, data):
        self.cp = [None]
        pos = 10
        count = struct.unpack_from(">H", data, 8)[0]
        i = 1
        while i < count:
            tag = data[pos]
            if tag == 1:
                n = struct.unpack_from(">H", data, pos + 1)[0]
                self.cp.append(("utf8", data[pos + 3:pos + 3 + n].decode("utf-8", "replace")))
                pos += 3 + n
            elif tag in (3, 4):
                self.cp.append(("num",))
                pos += 5
            elif tag in (5, 6):
                self.cp.append(("num",))
                self.cp.append(None)
                pos += 9
                i += 1
            elif tag in (7, 8, 16, 19, 20):
                self.cp.append((tag, struct.unpack_from(">H", data, pos + 1)[0]))
                pos += 3
            elif tag in (9, 10, 11, 12, 17, 18):
                a, b = struct.unpack_from(">HH", data, pos + 1)
                self.cp.append((tag, a, b))
                pos += 5
            elif tag == 15:
                self.cp.append(("mh",))
                pos += 4
            else:
                raise ValueError("bad constant tag %d" % tag)
            i += 1
        self.access, this, sup = struct.unpack_from(">HHH", data, pos)
        pos += 6
        self.name = self.class_name(this)
        self.super = self.class_name(sup) if sup else None
        n = struct.unpack_from(">H", data, pos)[0]
        pos += 2 + 2 * n
        pos = self.skip_members(data, pos)  # fields
        self.methods = {}
        n = struct.unpack_from(">H", data, pos)[0]
        pos += 2
        for _ in range(n):
            acc, ni, di, ac = struct.unpack_from(">HHHH", data, pos)
            pos += 8
            code = None
            for _ in range(ac):
                an, alen = struct.unpack_from(">HI", data, pos)
                if self.utf8(an) == "Code":
                    clen = struct.unpack_from(">I", data, pos + 10)[0]
                    code = data[pos + 14:pos + 14 + clen]
                pos += 6 + alen
            self.methods[(self.utf8(ni), self.utf8(di))] = (acc, code)

    def utf8(self, i):
        return self.cp[i][1]

    def class_name(self, i):
        return self.utf8(self.cp[i][1])

    def skip_members(self, data, pos):
        n = struct.unpack_from(">H", data, pos)[0]
        pos += 2
        for _ in range(n):
            ac = struct.unpack_from(">H", data, pos + 6)[0]
            pos += 8
            for _ in range(ac):
                pos += 6 + struct.unpack_from(">I", data, pos + 2)[0]
        return pos

    def member_ref(self, i):
        _, ci, nti = self.cp[i]
        _, ni, di = self.cp[nti]
        return self.class_name(ci), self.utf8(ni), self.utf8(di)

    def invokes(self, code):
        """(class, name, descriptor) of every invoke in a method body."""
        out = []
        pc = 0
        while pc < len(code):
            op = code[pc]
            if op in INVOKES:
                out.append(self.member_ref(struct.unpack_from(">H", code, pc + 1)[0]))
            if op == 0xAA:  # tableswitch
                p = (pc + 4) & ~3
                lo, hi = struct.unpack_from(">ii", code, p + 4)
                pc = p + 12 + 4 * (hi - lo + 1)
            elif op == 0xAB:  # lookupswitch
                p = (pc + 4) & ~3
                n = struct.unpack_from(">i", code, p + 4)[0]
                pc = p + 8 + 8 * n
            elif op == 0xC4:  # wide
                pc += 6 if code[pc + 1] == 0x84 else 4
            else:
                pc += 1 + OPLEN[op]
        return out


def classes_in(paths):
    """{name: ClassFile} from directories of .class files and jars (first definition wins)."""
    out = {}
    for path in paths:
        if os.path.isdir(path):
            for dp, _, fs in os.walk(path):
                for f in fs:
                    if f.endswith(".class"):
                        with open(os.path.join(dp, f), "rb") as fh:
                            c = ClassFile(fh.read())
                        out.setdefault(c.name, c)
        elif path.endswith(".jar") and os.path.isfile(path):
            with zipfile.ZipFile(path) as z:
                for e in z.namelist():
                    if e.endswith(".class") and not e.startswith("META-INF/"):
                        c = ClassFile(z.read(e))
                        out.setdefault(c.name, c)
    return out


def adapted(name):
    return name.startswith(ADAPTED)


def declared(classes):
    out = []
    for c in classes.values():
        if not adapted(c.name):
            continue
        for (name, desc), (acc, _) in c.methods.items():
            if acc & ACC_NATIVE:
                out.append((c.name, name, desc))
    return sorted(out)


def resolve(classes, cls, name, desc):
    """The class that declares cls.name(desc), walking superclasses."""
    while cls in classes:
        if (name, desc) in classes[cls].methods:
            return cls
        cls = classes[cls].super
    return None


def reached(app, libs):
    """Adapted natives reachable from any method of the app classes."""
    every = dict(libs)
    every.update(app)
    seen = set()
    natives = set()
    work = []
    for c in app.values():
        for (name, desc), (_, code) in c.methods.items():
            if code:
                work.extend(c.invokes(code))
    while work:
        cls, name, desc = work.pop()
        owner = resolve(every, cls, name, desc)
        if owner is None or owner in app:
            continue
        key = (owner, name, desc)
        if key in seen:
            continue
        seen.add(key)
        acc, code = every[owner].methods[(name, desc)]
        if acc & ACC_NATIVE:
            if adapted(owner):
                natives.add(key)
            continue
        if code:
            work.extend(every[owner].invokes(code))
        # Code a reached class runs without a plain invoke: its finalizer, and its lambdas (the
        # Cleaner that CleanableMat registers calls n_delete from one).
        for (mname, mdesc) in every[owner].methods:
            if mname == "finalize" or mname.startswith("lambda$"):
                work.append((owner, mname, mdesc))
    return natives


def read_entries(path, columns):
    out = {}
    if not os.path.exists(path):
        return out
    with open(path) as fh:
        for n, line in enumerate(fh, 1):
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < columns:
                sys.exit("%s:%d: expected %d columns" % (path, n, columns))
            out[tuple(parts[:3])] = parts[3:]
    return out


def main(argv):
    if len(argv) >= 2 and argv[1] == "declare":
        for c, n, d in declared(classes_in(argv[2:])):
            print(c, n, d)
        return 0
    if len(argv) >= 2 and argv[1] == "check":
        opts = {}
        key = None
        for a in argv[2:]:
            if a.startswith("--"):
                key = a[2:]
                opts.setdefault(key, [])
            else:
                opts[key].append(a)
        app = {k: v for k, v in classes_in(opts["classes"]).items() if k.startswith("org/photonvision/")}
        libs = classes_in(opts.get("libs", []))
        decl = set(read_entries(opts["list"][0], 3))
        table = read_entries(opts["table"][0], 4)
        pending = read_entries(opts["pending"][0], 4)
        bad = False
        for entries, what in ((table, "natives.table"), (pending, "pending.list")):
            for k in sorted(set(entries) - decl):
                print("%s: %s %s %s is not a declared native" % (what, *k))
                bad = True
        for k in sorted(set(table) & set(pending)):
            print("pending.list: %s %s %s is implemented; remove it" % k)
            bad = True
        hit = reached(app, libs)
        missing = sorted(hit - set(table) - set(pending))
        for k in missing:
            print("reached, not implemented, not pending: %s %s %s" % k)
        print("adapter check: %d declared, %d implemented, %d reached (%d implemented, %d pending, %d missing)"
              % (len(decl), len(table), len(hit), len(hit & set(table)), len(hit & set(pending)), len(missing)))
        if "write-reached" in opts:
            with open(opts["write-reached"][0], "w") as fh:
                for k in sorted(hit):
                    fh.write("%s %s %s\n" % k)
        return 1 if (bad or missing) else 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
