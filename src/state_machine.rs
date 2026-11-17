use std::cell::Cell;
use std::collections::HashMap;
use std::hash::Hash;

pub type Transitions<E, S> = HashMap<(S, E), S>;

pub struct StateMachine<E, S: Copy> {
    table:   Transitions<E, S>,
    current: Cell<S>,
}

impl<E, S> StateMachine<E, S>
where
    E: Eq + Hash,
    S: Eq + Hash + Copy,
{
    pub fn new(table: Transitions<E, S>, initial: S) -> Self {
        Self { table, current: Cell::new(initial) }
    }

    pub fn emit(&self, event: E) -> Option<S> {
        let key = (self.current.get(), event);
        self.table.get(&key).copied().inspect(|&s| self.current.set(s))
    }

    pub fn state(&self) -> S {
        self.current.get()
    }
}
