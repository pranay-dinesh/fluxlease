//! Fixed separate chaining. Arena IDs stay stable until removal. Slot zero is
//! a sentinel, so an empty AVL child has zero height and footprint.
use std::ops::{Index, IndexMut};

pub(crate) type Id = u32;
pub type Key = (u64, u64);

pub(crate) fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Entry<T> {
    pub key: Key,
    pub data: T,
    next: Id,
}

pub(crate) struct Arena<T> {
    heads: Box<[Id]>,
    entries: Box<[Entry<T>]>,
    free: Id,
}

impl<T> Index<Id> for Arena<T> {
    type Output = Entry<T>;
    fn index(&self, i: Id) -> &Self::Output {
        &self.entries[i as usize]
    }
}
impl<T> IndexMut<Id> for Arena<T> {
    fn index_mut(&mut self, i: Id) -> &mut Self::Output {
        &mut self.entries[i as usize]
    }
}

impl<T: Default + Copy> Arena<T> {
    pub fn new(n: usize) -> Self {
        assert!(n > 0 && n < u32::MAX as usize);
        let mut entries = vec![Entry::default(); n + 1].into_boxed_slice();
        for (i, e) in entries.iter_mut().enumerate().take(n).skip(1) {
            e.next = i as Id + 1;
        }
        Self {
            heads: vec![0; n.next_power_of_two()].into_boxed_slice(),
            entries,
            free: 1,
        }
    }
    pub fn bytes(&self) -> usize {
        size_of_val(&*self.heads) + size_of_val(&*self.entries)
    }
    fn bucket(&self, key: Key) -> usize {
        mix(mix(key.0) ^ key.1) as usize & (self.heads.len() - 1)
    }
    pub fn full(&self) -> bool {
        self.free == 0
    }
    pub fn find(&self, key: Key) -> Id {
        let mut i = self.heads[self.bucket(key)];
        while i != 0 && self[i].key != key {
            i = self[i].next;
        }
        i
    }
    pub fn insert(&mut self, key: Key, data: T) -> Id {
        debug_assert_eq!(self.find(key), 0);
        let b = self.bucket(key);
        let i = self.free;
        assert_ne!(i, 0);
        self.free = self[i].next;
        self[i] = Entry {
            key,
            data,
            next: self.heads[b],
        };
        self.heads[b] = i;
        i
    }
    pub fn remove(&mut self, i: Id) {
        debug_assert_ne!(i, 0);
        let b = self.bucket(self[i].key);
        let next = self.entries[i as usize].next;
        let mut link = &mut self.heads[b];
        while *link != i {
            link = &mut self.entries[*link as usize].next;
        }
        *link = next;
        self[i].next = self.free;
        self.free = i;
    }
}

#[derive(Default, Clone, Copy)]
struct Lease {
    worker: usize,
    prev: Id,
    next: Id,
}
pub(crate) struct Directory {
    map: Arena<Lease>,
    oldest: Id,
    newest: Id,
}
impl Directory {
    pub fn new(n: usize) -> Self {
        Self {
            map: Arena::new(n),
            oldest: 0,
            newest: 0,
        }
    }
    pub fn bytes(&self) -> usize {
        self.map.bytes()
    }
    pub fn worker(&self, key: Key) -> Option<usize> {
        let id = self.map.find(key);
        (id != 0).then(|| self.map[id].data.worker)
    }
    pub fn complete(&mut self, key: Key, worker: usize) {
        let mut id = self.map.find(key);
        if id == 0 && self.map.full() {
            id = self.oldest;
        }
        if id != 0 {
            let Lease { prev, next, .. } = self.map[id].data;
            if prev == 0 {
                self.oldest = next;
            } else {
                self.map[prev].data.next = next;
            }
            if next == 0 {
                self.newest = prev;
            } else {
                self.map[next].data.prev = prev;
            }
            self.map.remove(id);
        }
        let i = self.map.insert(
            key,
            Lease {
                worker,
                prev: self.newest,
                next: 0,
            },
        );
        if self.newest == 0 {
            self.oldest = i;
        } else {
            self.map[self.newest].data.next = i;
        }
        self.newest = i;
    }
}
