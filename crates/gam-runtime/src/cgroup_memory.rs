//! The memory limit of the Linux control groups this process runs in.

use std::path::Path;

/// The tightest limit among the control groups around this process, and what they
/// still admit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CgroupMemory {
    pub limit_bytes: u64,
    /// Limit less use, in the group with the least of it. Inactive file cache counts as
    /// free: the kernel drops it before it refuses an allocation.
    pub available_bytes: u64,
}

/// The files of one controller version, and the `memory.stat` key of its file cache.
struct Files {
    limit: &'static str,
    used: &'static str,
    inactive: &'static str,
}

const V1: Files = Files {
    limit: "memory.limit_in_bytes",
    used: "memory.usage_in_bytes",
    inactive: "total_inactive_file ",
};
const V2: Files = Files {
    limit: "memory.max",
    used: "memory.current",
    inactive: "inactive_file ",
};

/// The limit on this process; `None` without one, and off Linux.
pub(crate) fn detect_cgroup_memory() -> Option<CgroupMemory> {
    let membership = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    let mounts = std::fs::read_to_string("/proc/self/mountinfo").ok()?;
    memory_of(&membership, &mounts)
}

fn memory_of(membership: &str, mounts: &str) -> Option<CgroupMemory> {
    // A version 1 memory controller does the accounting where there is one, also beside a
    // version 2 tree.
    let path_of = |version_1: bool| {
        membership.lines().find_map(|line| {
            let (controllers, path) = line.split_once(':')?.1.split_once(':')?;
            let found = if version_1 {
                controllers.split(',').any(|name| name == "memory")
            } else {
                controllers.is_empty()
            };
            found.then_some(path)
        })
    };
    let version_1 = path_of(true).is_some();
    let path = path_of(version_1)?;
    let files = if version_1 { V1 } else { V2 };
    let places = mounts.lines().filter_map(|line| {
        let (place, kind) = line.split_once(" - ")?;
        let mut kind = kind.split(' ');
        let found = if version_1 {
            kind.next() == Some("cgroup") && kind.nth(1)?.split(',').any(|name| name == "memory")
        } else {
            kind.next() == Some("cgroup2")
        };
        let mut place = place.split(' ').skip(3);
        found.then_some((place.next()?, Path::new(place.next()?)))
    });
    // Inside a container the mount can show only the tree below the container's own group, and
    // the path can lie outside it.
    let (below, mount) = places
        .map(|(root, mount)| (Path::new(path).strip_prefix(root).ok(), mount))
        .reduce(|first, next| if first.0.is_some() || next.0.is_none() { first } else { next })?;
    mount
        .join(below.unwrap_or(Path::new("")))
        .ancestors()
        .take_while(|group| group.starts_with(mount))
        .filter_map(|group| limit_of(group, &files))
        .reduce(|a, b| CgroupMemory {
            limit_bytes: a.limit_bytes.min(b.limit_bytes),
            available_bytes: a.available_bytes.min(b.available_bytes),
        })
}

/// One group's own limit; `None` when it has none, which version 2 spells `max`.
fn limit_of(group: &Path, files: &Files) -> Option<CgroupMemory> {
    let read = |file: &str| -> Option<String> { std::fs::read_to_string(group.join(file)).ok() };
    let number = |file: &str| -> Option<u64> { read(file)?.trim().parse().ok() };
    let limit_bytes = number(files.limit)?;
    let used = number(files.used).unwrap_or(0);
    let inactive = read("memory.stat")
        .and_then(|stat| {
            stat.lines()
                .find_map(|line| line.strip_prefix(files.inactive)?.trim().parse().ok())
        })
        .unwrap_or(0);
    // The two counters are not one reading. Where the cache exceeds the use it belongs to,
    // it earns no credit.
    let held = used.checked_sub(inactive).unwrap_or(used);
    Some(CgroupMemory {
        limit_bytes,
        available_bytes: limit_bytes.saturating_sub(held),
    })
}

#[cfg(test)]
mod tests {
    use super::{CgroupMemory, Files, V1, V2, memory_of};
    use std::path::Path;

    fn write_group(group: &Path, files: &Files, limit: &str, used: u64, inactive: u64) {
        std::fs::create_dir_all(group).expect("group");
        for (file, text) in [
            (files.limit, limit.to_string()),
            (files.used, used.to_string()),
            ("memory.stat", format!("anon 1\n{}{inactive}\nactive_file 2", files.inactive)),
        ] {
            std::fs::write(group.join(file), text + "\n").expect("file");
        }
    }

    fn limits(limit_bytes: u64, available_bytes: u64) -> Option<CgroupMemory> {
        Some(CgroupMemory { limit_bytes, available_bytes })
    }

    #[test]
    fn the_tightest_version_2_ancestor_binds() {
        let temp = tempfile::tempdir().expect("tempdir");
        let mount = temp.path();
        let mounts = format!("29 23 0:26 / {} rw,relatime - cgroup2 cgroup rw\n", mount.display());
        let observe = || memory_of("0::/job/step\n", &mounts);
        assert_eq!(observe(), None, "no group has a limit file");
        write_group(&mount.join("job/step"), &V2, "max", 700, 0);
        assert_eq!(observe(), None, "`max` is no limit");
        write_group(&mount.join("job"), &V2, "1000", 700, 200);
        assert_eq!(observe(), limits(1000, 500));
        write_group(&mount.join("job/step"), &V2, "2000", 1900, 0);
        assert_eq!(observe(), limits(1000, 100));
        write_group(&mount.join("job"), &V2, "1000", 100, 101);
        write_group(&mount.join("job/step"), &V2, "max", 0, 0);
        assert_eq!(observe(), limits(1000, 900), "more cache than use earns no credit");
        write_group(&mount.join("job"), &V2, "0", 0, 0);
        assert_eq!(observe(), limits(0, 0));
    }

    #[test]
    fn a_version_1_memory_controller_wins_over_the_version_2_tree() {
        let temp = tempfile::tempdir().expect("tempdir");
        let (unified, memory) = (temp.path().join("unified"), temp.path().join("memory"));
        write_group(&unified.join("job"), &V2, "10", 0, 0);
        write_group(&memory.join("job"), &V1, "2048", 1024, 256);
        let mounts = format!(
            "28 23 0:25 / {} rw - cgroup cgroup rw,cpu\n29 23 0:26 / {} rw - cgroup2 cgroup rw\n31 23 0:30 / {} rw - cgroup cgroup rw,memory\n",
            temp.path().join("cpu").display(),
            unified.display(),
            memory.display()
        );
        assert_eq!(memory_of("0::/job\n4:cpu:/job\n5:memory:/job\n", &mounts), limits(2048, 1280));
    }

    #[test]
    fn a_container_reads_the_part_of_the_tree_it_can_see() {
        let temp = tempfile::tempdir().expect("tempdir");
        let mount = temp.path().join("memory");
        write_group(&mount, &V1, "4096", 0, 0);
        let mounts = format!("9 8 0:30 /docker/ab {} rw - cgroup cgroup rw,memory\n", mount.display());
        assert_eq!(memory_of("5:memory:/docker/ab\n", &mounts), limits(4096, 4096));
        let foreign = temp.path().join("foreign");
        write_group(&foreign, &V1, "10", 0, 0);
        // The name of group `/docker/a` begins the name of `/docker/ab` without holding it.
        for root in ["/other", "/docker/a"] {
            let both = format!("7 8 0:30 {root} {} rw - cgroup cgroup rw,memory\n{mounts}", foreign.display());
            assert_eq!(memory_of("5:memory:/docker/ab\n", &both), limits(4096, 4096), "{root}");
        }
        // No memory controller in sight: the host's memory is the only bound.
        assert_eq!(memory_of("8:pids:/docker/ab\n0::/docker/ab\n", &mounts), None);
    }
}
