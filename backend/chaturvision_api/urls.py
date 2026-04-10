from django.urls import path

from . import views

urlpatterns = [
    path("", views.dashboard, name="dashboard"),
    path("health/", views.health, name="health"),
    path("upload-pgn/", views.upload_pgn, name="upload_pgn"),
    path("analyze-pgn/", views.analyze_pgn, name="analyze_pgn"),
]
