//! Model file reads during inference, for tensors too large for WASM memory.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;

use flare_loader::weights::FileReader;
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;

thread_local! {
    /// JavaScript functions cannot be `Send`, which a model's weights must be,
    /// so weights hold a key and the functions stay on the thread they came
    /// from.
    static READERS: RefCell<HashMap<u32, js_sys::Function>> = RefCell::default();
    static NEXT_KEY: Cell<u32> = const { Cell::new(0) };
}

/// Drops the function together with the weights that use it.
struct Registration(u32);

impl Registration {
    /// A method, because a closure that only names the field copies the key and
    /// drops the registration at once.
    fn key(&self) -> u32 {
        self.0
    }
}

impl Drop for Registration {
    fn drop(&mut self) {
        let _ = READERS.try_with(|readers| readers.borrow_mut().remove(&self.0));
    }
}

/// Wrap a synchronous `(offset, length) => Uint8Array`.
pub(crate) fn from_js(read: js_sys::Function) -> FileReader {
    let key = NEXT_KEY.replace(NEXT_KEY.get().wrapping_add(1));
    READERS.with(|readers| readers.borrow_mut().insert(key, read));
    let registration = Registration(key);
    Box::new(move |offset, out| {
        let read = READERS
            .with(|readers| readers.borrow().get(&registration.key()).cloned())
            .ok_or("the file belongs to another thread")?;
        let bytes = read
            .call2(
                &JsValue::NULL,
                &JsValue::from_f64(offset as f64),
                &JsValue::from_f64(out.len() as f64),
            )
            .map_err(|error| describe(&error))?
            .dyn_into::<js_sys::Uint8Array>()
            .map_err(|_| "the file reader did not return a Uint8Array")?;
        if bytes.length() as usize != out.len() {
            return Err(format!(
                "got {} of {} bytes at offset {offset}",
                bytes.length(),
                out.len()
            ));
        }
        bytes.copy_to(out);
        Ok(())
    })
}

/// The message of a thrown value, or its name: some browsers leave the message
/// of a failed file read empty.
fn describe(error: &JsValue) -> String {
    ["message", "name"]
        .iter()
        .filter_map(|&key| js_sys::Reflect::get(error, &key.into()).ok()?.as_string())
        .find(|text| !text.is_empty())
        .unwrap_or_else(|| "the stored file could not be read".into())
}
