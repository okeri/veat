use std::ffi::c_void;

use jni::objects::{GlobalRef, JObject};
use jni::{JNIEnv, JavaVM};

type R<T> = jni::errors::Result<T>;

pub(crate) struct MulticastLock(GlobalRef);

impl MulticastLock {
    fn with_env<T>(vm: *mut c_void, f: impl FnOnce(&mut JNIEnv) -> R<T>) -> R<T> {
        let vm = unsafe { JavaVM::from_raw(vm.cast())? };
        let mut env = vm.attach_current_thread()?;
        let result = f(&mut env);
        if env.exception_check().unwrap_or(false) {
            let _ = env.exception_describe();
            let _ = env.exception_clear();
        }
        result
    }

    pub(crate) fn acquire(vm: *mut c_void, activity: *mut c_void) -> R<Self> {
        Self::with_env(vm, |env| {
            let activity = unsafe { JObject::from_raw(activity.cast()) };
            let context = env.call_method(&activity, "getApplicationContext", "()Landroid/content/Context;", &[])?.l()?;
            let wifi_name = env.new_string("wifi")?;
            let wifi = env
                .call_method(&context, "getSystemService", "(Ljava/lang/String;)Ljava/lang/Object;", &[(&wifi_name).into()])?
                .l()?;
            let tag = env.new_string("veat-multicast")?;
            let lock = env
                .call_method(&wifi, "createMulticastLock", "(Ljava/lang/String;)Landroid/net/wifi/WifiManager$MulticastLock;", &[(&tag).into()])?
                .l()?;
            env.call_method(&lock, "setReferenceCounted", "(Z)V", &[false.into()])?;
            env.call_method(&lock, "acquire", "()V", &[])?;
            Ok(Self(env.new_global_ref(lock)?))
        })
    }

    pub(crate) fn release(&self, vm: *mut c_void) -> R<()> {
        Self::with_env(vm, |env| env.call_method(self.0.as_obj(), "release", "()V", &[]).map(|_| ()))
    }
}
