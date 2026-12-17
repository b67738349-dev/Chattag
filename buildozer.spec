[app]
title = Chattag
package.name = chattag
package.domain = org.chattag
source.dir = .
source.include_exts = py,png,jpg,kv,atlas,csv,jsonl
version = 1.0
requirements = python3,kivy
p4a.extra_args = --blacklist-requirements=charset-normalizer,charset_normalizer
orientation = portrait
fullscreen = 0
android.permissions = INTERNET
android.archs = arm64-v8a
android.api = 33
android.minapi = 24
android.ndk = 25b
android.build_tools = 34.0.0
android.accept_sdk_license = True

[buildozer]
log_level = 2
warn_on_root = 1
