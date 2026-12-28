[app]
title = Maho AI
package.name = mahoai
package.domain = org.maho
source.dir = .
source.include_exts = py,png,jpg,kv,atlas,json
version = 1.0
requirements = python3,pygame,requests,certifi,urllib3,idna,charset-normalizer,edge-tts,aiohttp,pyjnius,android
orientation = portrait
fullscreen = 1
android.permissions = INTERNET,RECORD_AUDIO
android.archs = arm64-v8a
android.accept_sdk_license = True

[buildozer]
log_level = 2
warn_on_root = 1