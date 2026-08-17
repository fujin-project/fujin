use super::graph::Graph;
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

type Builder = fn() -> Graph;

struct Registry {
    builders: HashMap<&'static str, Builder>,
}

impl Registry {
    fn new() -> Self {
        Registry {
            builders: HashMap::new(),
        }
    }

    pub fn register_builder(&mut self, name: &'static str, builder: Builder) {
        self.builders.insert(name, builder);
    }

    pub fn has(&self, name: &str) -> bool {
        self.builders.contains_key(name)
    }

    pub fn create(&self, name: &str) -> Option<Graph> {
        self.builders.get(name).map(|b| b())
    }
}

fn global_registry() -> &'static Mutex<Registry> {
    static REGISTRY: OnceLock<Mutex<Registry>> = OnceLock::new();
    REGISTRY.get_or_init(|| {
        let mut reg = Registry::new();
        reg.register_builder("unet2d", super::unet2d::build_unet2d_default);
        reg.register_builder("resnet18", super::resnet::build_resnet18_default);
        reg.register_builder("vit", super::vit::build_vit_default);
        reg.register_builder("swin", super::swin::build_swin_default);
        Mutex::new(reg)
    })
}

pub struct ArchitectureRegistry;

impl ArchitectureRegistry {
    pub fn has(name: &str) -> bool {
        global_registry().lock().unwrap().has(name)
    }

    pub fn create(name: &str) -> Option<Graph> {
        global_registry().lock().unwrap().create(name)
    }
}
