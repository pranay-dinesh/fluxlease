//! An AVL tree ordered by last touch. New touches always append at the
//! right edge. Moving a key detaches its node and reuses the same arena ID.
use crate::index::{Arena, Id, Key};

#[derive(Clone, Copy, Default)]
struct Node {
    stamp: u64,
    footprint: u64,
    sum: u64,
    child: [Id; 2],
    height: i8,
}
pub struct ShadowLru {
    nodes: Arena<Node>,
    root: Id,
    clock: u64,
}
impl ShadowLru {
    pub fn new(capacity: usize) -> Self {
        Self {
            nodes: Arena::new(capacity),
            root: 0,
            clock: 0,
        }
    }
    pub(crate) fn bytes(&self) -> usize {
        self.nodes.bytes()
    }
    fn node(&self, i: Id) -> Node {
        self.nodes[i].data
    }
    fn refresh(&mut self, i: Id) {
        let [l, r] = self.node(i).child.map(|j| self.node(j));
        let n = &mut self.nodes[i].data;
        n.sum = l.sum + r.sum + n.footprint;
        n.height = 1 + l.height.max(r.height);
    }
    // Promote the child on side d.
    fn rotate(&mut self, i: Id, d: usize) -> Id {
        let j = self.node(i).child[d];
        self.nodes[i].data.child[d] = self.node(j).child[1 - d];
        self.nodes[j].data.child[1 - d] = i;
        self.refresh(i);
        self.refresh(j);
        j
    }
    fn balance(&mut self, i: Id) -> Id {
        self.refresh(i);
        let [l, r] = self.node(i).child.map(|j| self.node(j).height);
        if (l - r).abs() <= 1 {
            return i;
        }
        let d = usize::from(r > l);
        let j = self.node(i).child[d];
        let c = self.node(j).child;
        if self.node(c[1 - d]).height > self.node(c[d]).height {
            self.nodes[i].data.child[d] = self.rotate(j, 1 - d);
        }
        self.rotate(i, d)
    }
    fn append(&mut self, i: Id, new: Id) -> Id {
        if i == 0 {
            return new;
        }
        self.nodes[i].data.child[1] = self.append(self.node(i).child[1], new);
        self.balance(i)
    }
    fn pop_min(&mut self, i: Id) -> (Id, Id) {
        let [l, r] = self.node(i).child;
        if l == 0 {
            return (r, i);
        }
        let (left, first) = self.pop_min(l);
        self.nodes[i].data.child[0] = left;
        (self.balance(i), first)
    }
    fn detach(&mut self, i: Id, stamp: u64) -> Id {
        let n = self.node(i);
        if n.stamp != stamp {
            let d = usize::from(stamp > n.stamp);
            self.nodes[i].data.child[d] = self.detach(n.child[d], stamp);
            return self.balance(i);
        }
        let [l, r] = n.child;
        if r == 0 {
            return l;
        }
        let (right, j) = self.pop_min(r);
        self.nodes[j].data.child = [l, right];
        self.balance(j)
    }
    /// Inclusive suffix weight, or None for an absent/evicted session.
    pub fn distance(&self, key: Key) -> Option<u64> {
        let id = self.nodes.find(key);
        if id == 0 {
            return None;
        }
        let stamp = self.node(id).stamp;
        let mut i = self.root;
        let mut sum = 0;
        loop {
            let n = self.node(i);
            if stamp <= n.stamp {
                sum += n.footprint + self.node(n.child[1]).sum;
                if stamp == n.stamp {
                    return Some(sum);
                }
                i = n.child[0];
            } else {
                i = n.child[1];
            }
        }
    }
    /// Footprints are token counts. Their total must fit in u64.
    pub fn touch(&mut self, key: Key, footprint: u64) {
        let mut id = self.nodes.find(key);
        if id != 0 {
            if self.node(id).stamp == self.clock && self.node(id).footprint == footprint {
                return;
            }
            self.root = self.detach(self.root, self.node(id).stamp);
        } else {
            if self.nodes.full() {
                let (root, old) = self.pop_min(self.root);
                self.root = root;
                self.nodes.remove(old);
            }
            id = self.nodes.insert(key, Node::default());
        }
        self.clock = self
            .clock
            .checked_add(1)
            .expect("shadow timestamp exhausted");
        self.nodes[id].data = Node {
            stamp: self.clock,
            footprint,
            sum: footprint,
            height: 1,
            child: [0; 2],
        };
        self.root = self.append(self.root, id);
    }
}
