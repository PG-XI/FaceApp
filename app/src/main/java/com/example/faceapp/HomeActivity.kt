package com.example.faceapp

import android.app.Activity
import android.content.Intent
import android.os.Bundle
import android.view.View

/** 首页：深蓝卡片风格入口（01 人脸身份注册 / 02 人脸识别检测） */
class HomeActivity : Activity() {

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_home)
        findViewById<View>(R.id.cardRegister).setOnClickListener {
            startActivity(
                Intent(this, MainActivity::class.java)
                    .putExtra(MainActivity.EXTRA_REGISTER_MODE, true)
            )
        }
        findViewById<View>(R.id.cardDetect).setOnClickListener {
            startActivity(Intent(this, MainActivity::class.java))
        }
    }
}
