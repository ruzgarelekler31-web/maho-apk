[app]
title = Maho AI
package.name = mahoai
package.domain = org.maho
source.dir = .
source.include_exts = py,png,jpg,kv,atlas,json,wav,ogg
version = 1.0

requirements = python3,pygame,requests,certifi,urllib3,idna,charset-normalizer,edge-tts,aiohttp,pyjnius,android

orientation = portrait
fullscreen = 1
android.permissions = INTERNET,RECORD_AUDIO

android.api = 34
android.minapi = 24
android.ndk = 25b
android.sdk = 34
android.build_tools_version = 34.0.0
android.accept_sdk_license = True
android.archs = arm64-v8a
android.allow_backup = True
p4a.branch = master

[buildozer]
log_level = 2
warn_on_root = 1
