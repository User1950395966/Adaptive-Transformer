import archive_e6_execution as archive
import resume_e6_instance_migration as bridge
archive.train_pairing = bridge.train_pairing_migrated
archive.main()
